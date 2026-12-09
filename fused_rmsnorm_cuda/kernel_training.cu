#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>

namespace {
constexpr int threads = 256;
constexpr int rows_per_tile = 32;

template <typename T>
__device__ T block_sum(T partial) {
  __shared__ T reduction[threads];
  const int lane = threadIdx.x;
  reduction[lane] = partial;
  __syncthreads();
  for (int offset = threads / 2; offset > 0; offset /= 2) {
    if (lane < offset) {
      reduction[lane] += reduction[lane + offset];
    }
    __syncthreads();
  }
  return reduction[0];
}

template <typename T>
__device__ T inverse_sqrt(T value) {
  if constexpr (std::is_same_v<T, float>) {
    return rsqrtf(value);
  } else {
    return rsqrt(value);
  }
}

template <typename T>
__global__ void forward_rows(const T* x, const T* residual, const T* weight, int width,
                             T epsilon, T* y, T* result, T* inverse) {
  const int row = blockIdx.x;
  const int base = row * width;
  T partial = 0;
  for (int column = threadIdx.x; column < width; column += threads) {
    const int index = base + column;
    const T sum = x[index] + residual[index];
    result[index] = sum;
    partial += sum * sum;
  }
  const T inv = inverse_sqrt(block_sum(partial) / static_cast<T>(width) + epsilon);
  if (threadIdx.x == 0) {
    inverse[row] = inv;
  }
  for (int column = threadIdx.x; column < width; column += threads) {
    const int index = base + column;
    y[index] = (result[index] * inv) * weight[column];
  }
}

template <typename T>
__global__ void backward_rows(const T* residual, const T* inverse, const T* weight,
                              const T* dy, const T* dr_out, int width, T* dx, T* dr) {
  const int row = blockIdx.x;
  const int base = row * width;
  const T inv = inverse[row];
  T correction = 0;
  if (dy != nullptr) {
    T partial = 0;
    for (int column = threadIdx.x; column < width; column += threads) {
      const int index = base + column;
      // Work in normalized coordinates to avoid explicitly squaring the row inverse.
      partial += (residual[index] * inv) * (dy[index] * weight[column]);
    }
    correction = block_sum(partial) / static_cast<T>(width);
  }
  for (int column = threadIdx.x; column < width; column += threads) {
    const int index = base + column;
    T value = dr_out == nullptr ? T(0) : dr_out[index];
    if (dy != nullptr) {
      const T weighted = dy[index] * weight[column];
      value += inv * (weighted - (residual[index] * inv) * correction);
    }
    dx[index] = value;
    dr[index] = value;
  }
}

template <typename T>
__global__ void gamma_partials(const T* dy, const T* residual, const T* inverse,
                               int rows, int width, int column_blocks, T* partials) {
  // Each column gets one partial sum per row tile, with no concurrent updates.
  const int tile = blockIdx.x / column_blocks;
  const int column = (blockIdx.x % column_blocks) * threads + threadIdx.x;
  if (column >= width) {
    return;
  }
  const int first_row = tile * rows_per_tile;
  T sum = 0;
  for (int row = first_row; row < first_row + rows_per_tile && row < rows; ++row) {
    const int index = row * width + column;
    sum += dy[index] * (residual[index] * inverse[row]);
  }
  partials[tile * width + column] = sum;
}

template <typename T>
__global__ void gamma_finish(const T* partials, int tiles, int width, T* dgamma) {
  const int column = blockIdx.x * threads + threadIdx.x;
  if (column >= width) {
    return;
  }
  T sum = 0;
  for (int tile = 0; tile < tiles; ++tile) {
    sum += partials[tile * width + column];
  }
  dgamma[column] = sum;
}

void check_base(const at::Tensor& residual, const at::Tensor& weight) {
  TORCH_CHECK(residual.is_cuda() && weight.device() == residual.device(), "expected one common device");
  TORCH_CHECK(residual.scalar_type() == at::kFloat || residual.scalar_type() == at::kDouble,
              "training requires float32 or float64");
  TORCH_CHECK(weight.scalar_type() == residual.scalar_type(), "expected all inputs to have the same dtype");
  TORCH_CHECK(residual.dim() == 2 && weight.dim() == 1 && residual.size(1) == weight.size(0) &&
                  residual.numel() > 0 && residual.numel() <= INT_MAX - threads,
              "expected compatible nonempty tensors within the index limit");
  TORCH_CHECK(residual.is_contiguous() && weight.is_contiguous(), "expected contiguous tensors");
}

using Outputs = std::tuple<at::Tensor, at::Tensor, at::Tensor>;

Outputs forward_cuda(const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight,
                     double epsilon) {
  check_base(residual, weight);
  TORCH_CHECK(x.device() == residual.device(), "expected one common device");
  TORCH_CHECK(x.scalar_type() == residual.scalar_type(), "expected all inputs to have the same dtype");
  TORCH_CHECK(x.sizes() == residual.sizes(), "expected compatible nonempty tensors within the index limit");
  TORCH_CHECK(x.is_contiguous(), "expected contiguous tensors");
  TORCH_CHECK(std::isfinite(epsilon) && epsilon > 0, "invalid epsilon");
  if (x.scalar_type() == at::kFloat) {
    TORCH_CHECK(epsilon <= std::numeric_limits<float>::max() && static_cast<float>(epsilon) > 0,
                "invalid epsilon");
  }

  const c10::cuda::CUDAGuard guard(residual.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(residual.get_device()).stream();
  const int rows = static_cast<int>(x.size(0));
  const int width = static_cast<int>(x.size(1));
  auto y = at::empty_like(x);
  auto result = at::empty_like(residual);
  auto inverse = at::empty({rows, 1}, residual.options());
  AT_DISPATCH_FLOATING_TYPES(residual.scalar_type(), "rmsnorm_training_forward", [&] {
    forward_rows<<<rows, threads, 0, stream>>>(
        x.const_data_ptr<scalar_t>(), residual.const_data_ptr<scalar_t>(), weight.const_data_ptr<scalar_t>(),
        width, static_cast<scalar_t>(epsilon), y.data_ptr<scalar_t>(), result.data_ptr<scalar_t>(),
        inverse.data_ptr<scalar_t>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, result, inverse};
}

at::Tensor contiguous_gradient(const std::optional<at::Tensor>& gradient, const at::Tensor& residual) {
  if (!gradient.has_value()) {
    return {};
  }
  TORCH_CHECK(gradient->device() == residual.device() && gradient->scalar_type() == residual.scalar_type() &&
                  gradient->sizes() == residual.sizes() && gradient->layout() == at::kStrided,
              "upstream gradients must match the training outputs");
  return gradient->contiguous();
}

Outputs backward_cuda(const at::Tensor& residual, const at::Tensor& inverse, const at::Tensor& weight,
                      const std::optional<at::Tensor>& dy, const std::optional<at::Tensor>& dr_out) {
  check_base(residual, weight);
  const int rows = static_cast<int>(residual.size(0));
  const int width = static_cast<int>(residual.size(1));
  TORCH_CHECK(inverse.device() == residual.device() && inverse.scalar_type() == residual.scalar_type() &&
                  inverse.dim() == 2 && inverse.size(0) == rows && inverse.size(1) == 1 && inverse.is_contiguous(),
              "expected a matching contiguous row inverse");
  const c10::cuda::CUDAGuard guard(residual.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(residual.get_device()).stream();
  const auto normalized_grad = contiguous_gradient(dy, residual);
  const auto residual_grad = contiguous_gradient(dr_out, residual);
  auto dx = at::empty_like(residual);
  auto dr = at::empty_like(residual);
  auto dgamma = normalized_grad.defined() ? at::empty_like(weight) : at::zeros_like(weight);
  AT_DISPATCH_FLOATING_TYPES(residual.scalar_type(), "rmsnorm_training_backward", [&] {
    const auto* residual_data = residual.const_data_ptr<scalar_t>();
    const auto* inverse_data = inverse.const_data_ptr<scalar_t>();
    const auto* dy_data = normalized_grad.defined() ? normalized_grad.const_data_ptr<scalar_t>() : nullptr;
    const auto* dr_data = residual_grad.defined() ? residual_grad.const_data_ptr<scalar_t>() : nullptr;
    backward_rows<<<rows, threads, 0, stream>>>(
        residual_data, inverse_data, weight.const_data_ptr<scalar_t>(), dy_data, dr_data, width,
        dx.data_ptr<scalar_t>(), dr.data_ptr<scalar_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (dy_data != nullptr) {
      const int tiles = (rows + rows_per_tile - 1) / rows_per_tile;
      const int column_blocks = (width + threads - 1) / threads;
      auto partials = at::empty({tiles, width}, residual.options());
      gamma_partials<<<tiles * column_blocks, threads, 0, stream>>>(
          dy_data, residual_data, inverse_data, rows, width, column_blocks, partials.data_ptr<scalar_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      gamma_finish<<<column_blocks, threads, 0, stream>>>(
          partials.const_data_ptr<scalar_t>(), tiles, width, dgamma.data_ptr<scalar_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  });
  return {dx, dr, dgamma};
}

// Benchmark-only fused FP32 backward candidate. Each block owns a fixed row set
// (row = block, block + grid, ...), writes dX and dR for those rows, and keeps one dgamma
// partial per column in registers. A second kernel sums the per-block partials in block
// order. There are no atomics, so outputs are bitwise repeatable for one shape and grid.
constexpr int fused_max_vectors = 4;  // float4 groups per thread: width <= 4 * 4 * threads.
constexpr int fused_max_width = 4 * fused_max_vectors * threads;
constexpr int fused_blocks_per_sm = 2;
constexpr int finish_threads = 128;

__device__ float block_sum_ordered(float value, float* warp_sums) {
  // Fixed shuffle tree per warp, then a fixed warp order read identically by every thread.
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  if (threadIdx.x % 32 == 0) {
    warp_sums[threadIdx.x / 32] = value;
  }
  __syncthreads();
  float total = 0;
  for (int warp = 0; warp < threads / 32; ++warp) {
    total += warp_sums[warp];
  }
  __syncthreads();  // The next row may overwrite warp_sums.
  return total;
}

__device__ float4 load4(const float* base, int vector) {
  return reinterpret_cast<const float4*>(base)[vector];
}

__device__ void store4(float* base, int vector, float4 value) {
  reinterpret_cast<float4*>(base)[vector] = value;
}

__device__ float scaled_dot4(float4 r, float4 g, float4 w, float inv) {
  return (r.x * inv) * (g.x * w.x) + (r.y * inv) * (g.y * w.y) + (r.z * inv) * (g.z * w.z) +
         (r.w * inv) * (g.w * w.w);
}

__device__ float grad4_lane(float base, float r, float g, float w, float inv, float correction) {
  return base + inv * (g * w - (r * inv) * correction);
}

template <int Vectors>
__global__ void __launch_bounds__(threads, fused_blocks_per_sm)
fused_backward_rows_fp32(const float* residual, const float* inverse, const float* weight, const float* dy,
                         const float* dr_out, int rows, int width, float* dx, float* dr, float* partials) {
  __shared__ float warp_sums[threads / 32];
  const int vectors = width / 4;
  float4 w[Vectors];
  float4 gamma[Vectors];
#pragma unroll
  for (int k = 0; k < Vectors; ++k) {
    const int v = threadIdx.x + k * threads;
    w[k] = v < vectors ? load4(weight, v) : make_float4(0, 0, 0, 0);
    gamma[k] = make_float4(0, 0, 0, 0);
  }
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const size_t base = static_cast<size_t>(row) * width;
    const float inv = inverse[row];
    float4 r[Vectors];
    float4 g[Vectors];
    float partial = 0;
#pragma unroll
    for (int k = 0; k < Vectors; ++k) {
      const int v = threadIdx.x + k * threads;
      r[k] = v < vectors ? load4(residual + base, v) : make_float4(0, 0, 0, 0);
      g[k] = v < vectors ? load4(dy + base, v) : make_float4(0, 0, 0, 0);
      partial += scaled_dot4(r[k], g[k], w[k], inv);
    }
    const float correction = block_sum_ordered(partial, warp_sums) / static_cast<float>(width);
#pragma unroll
    for (int k = 0; k < Vectors; ++k) {
      const int v = threadIdx.x + k * threads;
      if (v >= vectors) {
        continue;
      }
      const float4 b = dr_out == nullptr ? make_float4(0, 0, 0, 0) : load4(dr_out + base, v);
      const float4 value = make_float4(grad4_lane(b.x, r[k].x, g[k].x, w[k].x, inv, correction),
                                       grad4_lane(b.y, r[k].y, g[k].y, w[k].y, inv, correction),
                                       grad4_lane(b.z, r[k].z, g[k].z, w[k].z, inv, correction),
                                       grad4_lane(b.w, r[k].w, g[k].w, w[k].w, inv, correction));
      store4(dx + base, v, value);
      store4(dr + base, v, value);
      gamma[k].x += g[k].x * (r[k].x * inv);
      gamma[k].y += g[k].y * (r[k].y * inv);
      gamma[k].z += g[k].z * (r[k].z * inv);
      gamma[k].w += g[k].w * (r[k].w * inv);
    }
  }
#pragma unroll
  for (int k = 0; k < Vectors; ++k) {
    const int v = threadIdx.x + k * threads;
    if (v < vectors) {
      store4(partials + static_cast<size_t>(blockIdx.x) * width, v, gamma[k]);
    }
  }
}

__global__ void gamma_finish_ordered(const float* partials, int blocks, int width, float* dgamma) {
  const int column = blockIdx.x * finish_threads + threadIdx.x;
  if (column >= width) {
    return;
  }
  float sum = 0;
  // Unrolling lets loads issue early; the dependent additions keep block order.
#pragma unroll 8
  for (int block = 0; block < blocks; ++block) {
    sum += partials[static_cast<size_t>(block) * width + column];
  }
  dgamma[column] = sum;
}

bool aligned16(const void* pointer) {
  return reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0;
}

bool fused_gradient_ok(const std::optional<at::Tensor>& gradient, const at::Tensor& residual) {
  // A noncontiguous gradient is copied into a fresh allocation, so only a contiguous one can be misaligned.
  return gradient->layout() == at::kStrided && gradient->device() == residual.device() &&
         gradient->scalar_type() == residual.scalar_type() && gradient->sizes() == residual.sizes() &&
         (!gradient->is_contiguous() || aligned16(gradient->const_data_ptr()));
}

bool fused_eligible(const at::Tensor& residual, const at::Tensor& weight, const std::optional<at::Tensor>& dy,
                    const std::optional<at::Tensor>& dr_out) {
  check_base(residual, weight);
  const int64_t width = residual.size(1);
  return residual.scalar_type() == at::kFloat && width % 4 == 0 && width <= fused_max_width &&
         aligned16(residual.const_data_ptr()) && aligned16(weight.const_data_ptr()) && dy.has_value() &&
         fused_gradient_ok(dy, residual) && (!dr_out.has_value() || fused_gradient_ok(dr_out, residual));
}

int fused_grid(int rows, int sm_count) {
  // Balance rows so every block runs ceil(rows / max_grid) or one fewer rows: 128 rows on 58 SMs
  // gives 64 blocks of 2 rows, not 116 blocks with a 2-row tail and 52 extra partial rows.
  const int max_grid = std::max(1, fused_blocks_per_sm * sm_count);
  const int rows_per_block = (rows + max_grid - 1) / max_grid;
  return (rows + rows_per_block - 1) / rows_per_block;
}

template <int Vectors>
void launch_fused_rows(int grid, cudaStream_t stream, const float* residual, const float* inverse,
                       const float* weight, const float* dy, const float* dr_out, int rows, int width, float* dx,
                       float* dr, float* partials) {
  fused_backward_rows_fp32<Vectors><<<grid, threads, 0, stream>>>(residual, inverse, weight, dy, dr_out, rows,
                                                                  width, dx, dr, partials);
}

Outputs backward_fused_cuda(const at::Tensor& residual, const at::Tensor& inverse, const at::Tensor& weight,
                            const std::optional<at::Tensor>& dy, const std::optional<at::Tensor>& dr_out) {
  if (!fused_eligible(residual, weight, dy, dr_out)) {
    return backward_cuda(residual, inverse, weight, dy, dr_out);  // Explicit, unchanged legacy path.
  }
  const int rows = static_cast<int>(residual.size(0));
  const int width = static_cast<int>(residual.size(1));
  TORCH_CHECK(inverse.device() == residual.device() && inverse.scalar_type() == residual.scalar_type() &&
                  inverse.dim() == 2 && inverse.size(0) == rows && inverse.size(1) == 1 && inverse.is_contiguous(),
              "expected a matching contiguous row inverse");
  const c10::cuda::CUDAGuard guard(residual.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(residual.get_device()).stream();
  const auto normalized_grad = contiguous_gradient(dy, residual);
  const auto residual_grad = contiguous_gradient(dr_out, residual);
  // The grid depends only on rows and the SM count, so repeated calls on one device reduce identically.
  const int grid = fused_grid(rows, at::cuda::getCurrentDeviceProperties()->multiProcessorCount);
  auto dx = at::empty_like(residual);
  auto dr = at::empty_like(residual);
  auto dgamma = at::empty_like(weight);
  auto partials = at::empty({grid, width}, residual.options());
  const float* dr_data = residual_grad.defined() ? residual_grad.const_data_ptr<float>() : nullptr;
  const int vectors_per_thread = (width / 4 + threads - 1) / threads;
  const auto launch = vectors_per_thread == 1   ? &launch_fused_rows<1>
                      : vectors_per_thread == 2 ? &launch_fused_rows<2>
                      : vectors_per_thread == 3 ? &launch_fused_rows<3>
                                                : &launch_fused_rows<4>;
  launch(grid, stream, residual.const_data_ptr<float>(), inverse.const_data_ptr<float>(),
         weight.const_data_ptr<float>(), normalized_grad.const_data_ptr<float>(), dr_data, rows, width,
         dx.data_ptr<float>(), dr.data_ptr<float>(), partials.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  gamma_finish_ordered<<<(width + finish_threads - 1) / finish_threads, finish_threads, 0, stream>>>(
      partials.const_data_ptr<float>(), grid, width, dgamma.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, dr, dgamma};
}

bool backward_fused_eligible_cuda(const at::Tensor& residual, const at::Tensor& weight,
                                  const std::optional<at::Tensor>& dy, const std::optional<at::Tensor>& dr_out) {
  return fused_eligible(residual, weight, dy, dr_out);
}
}  // namespace

TORCH_LIBRARY_IMPL(rmsnorm_training, CUDA, module) {
  module.impl("forward", forward_cuda);
  module.impl("backward", backward_cuda);
  module.impl("backward_fused", backward_fused_cuda);
  module.impl("backward_fused_eligible", backward_fused_eligible_cuda);
}
