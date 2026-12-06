#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <climits>
#include <cmath>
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
}  // namespace

TORCH_LIBRARY_IMPL(rmsnorm_training, CUDA, module) {
  module.impl("forward", forward_cuda);
  module.impl("backward", backward_cuda);
}
