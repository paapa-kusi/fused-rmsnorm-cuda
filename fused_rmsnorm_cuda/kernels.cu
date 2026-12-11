// Fused residual-add + RMSNorm for CUDA: FP32, FP16 and BF16 vectorized kernels, a generic scalar
// fallback (any width or alignment, plus FP64), and a deterministic backward.
//
// Numerics match Hugging Face / vLLM RMSNorm: s = round_T(x + residual); inv = rsqrt(mean(s^2) + eps)
// accumulated in FP32; y = round_T(w * round_T(s * inv)). Backward accumulates everything in FP32 and
// rounds dX and dgamma once at the end. dgamma uses per-block partials summed in a fixed order, so
// results are bitwise repeatable on one device (no atomics).
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <tuple>
#include <type_traits>

namespace {
constexpr int kWarp = 32;
constexpr int kMaxPacksPerThread = 8;
constexpr int kMaxThreads = 1024;

template <typename T>
struct AccOf { using type = float; };
template <>
struct AccOf<double> { using type = double; };
template <typename T>
using Acc = typename AccOf<T>::type;

template <typename T>
struct alignas(16) Pack { T v[16 / sizeof(T)]; };

// Row data is touched once: streaming (evict-first) hints keep it from displacing useful L2 lines.
template <typename T>
__device__ __forceinline__ Pack<T> load_stream(const T* p) {
  const float4 v = __ldcs(reinterpret_cast<const float4*>(p));
  return *reinterpret_cast<const Pack<T>*>(&v);
}
template <typename T>
__device__ __forceinline__ void store_stream(T* p, const Pack<T>& v) {
  __stcs(reinterpret_cast<float4*>(p), *reinterpret_cast<const float4*>(&v));
}

template <typename A>
__device__ __forceinline__ A warp_sum(A v) {
#pragma unroll
  for (int o = kWarp / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Fixed-order block sum: shuffle tree per warp, then a fixed warp order. `shared` holds 32 entries.
template <bool kReuse = true, typename A>
__device__ __forceinline__ A block_sum(A v, A* shared) {
  v = warp_sum(v);
  const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp, warps = (blockDim.x + kWarp - 1) / kWarp;
  if (lane == 0) shared[warp] = v;
  __syncthreads();
  A total = 0;
  for (int w = 0; w < warps; ++w) total += shared[w];
  if constexpr (kReuse) __syncthreads();  // `shared` may be reused by the next reduction
  return total;
}

template <typename A>
__device__ __forceinline__ A rsqrt_acc(A v) {
  if constexpr (std::is_same_v<A, float>) return rsqrtf(v); else return rsqrt(v);
}

// ------------------------------------------------------------------ vectorized forward (one row per block)
template <typename T, int PPT, bool kRes>
__global__ void fwd_vec(const T* x, const T* res, const T* __restrict__ w, T* y, T* sum_out,
                        float* __restrict__ inv_out, int width, float eps) {
  // x/res may alias y/sum_out (in-place variant): every thread reads then writes only its own packs.
  constexpr int V = 16 / sizeof(T);
  __shared__ float shared[kWarp];
  const int packs = width / V;
  const size_t base = static_cast<size_t>(blockIdx.x) * width;
  Pack<T> s[PPT];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < PPT; ++k) {
    const int p = threadIdx.x + k * blockDim.x;
    if (p < packs) {
      const Pack<T> xp = load_stream(x + base + p * V);
      if constexpr (kRes) {
        const Pack<T> rp = load_stream(res + base + p * V);
#pragma unroll
        for (int j = 0; j < V; ++j) s[k].v[j] = static_cast<T>(static_cast<float>(xp.v[j]) + static_cast<float>(rp.v[j]));
        store_stream(sum_out + base + p * V, s[k]);
      } else {
        s[k] = xp;
      }
#pragma unroll
      for (int j = 0; j < V; ++j) { const float f = static_cast<float>(s[k].v[j]); ss += f * f; }
    }
  }
  const float inv = rsqrtf(block_sum<false>(ss, shared) / static_cast<float>(width) + eps);
  if (threadIdx.x == 0) inv_out[blockIdx.x] = inv;
#pragma unroll
  for (int k = 0; k < PPT; ++k) {
    const int p = threadIdx.x + k * blockDim.x;
    if (p < packs) {
      const Pack<T> wp = *reinterpret_cast<const Pack<T>*>(w + p * V);
      Pack<T> o;
#pragma unroll
      for (int j = 0; j < V; ++j) {
        const T n = static_cast<T>(static_cast<float>(s[k].v[j]) * inv);
        o.v[j] = static_cast<T>(static_cast<float>(wp.v[j]) * static_cast<float>(n));
      }
      store_stream(y + base + p * V, o);
    }
  }
}

// ------------------------------------------------------------------ scalar forward fallback
template <typename T, bool kRes>
__global__ void fwd_scalar(const T* x, const T* res, const T* w, T* y, T* sum_out, Acc<T>* inv_out, int width,
                           Acc<T> eps) {
  using A = Acc<T>;
  __shared__ A shared[kWarp];
  const size_t base = static_cast<size_t>(blockIdx.x) * width;
  A ss = 0;
  for (int c = threadIdx.x; c < width; c += blockDim.x) {
    T s = x[base + c];
    if constexpr (kRes) { s = static_cast<T>(static_cast<A>(s) + static_cast<A>(res[base + c])); sum_out[base + c] = s; }
    ss += static_cast<A>(s) * static_cast<A>(s);
  }
  const A inv = rsqrt_acc<A>(block_sum<false>(ss, shared) / static_cast<A>(width) + eps);
  if (threadIdx.x == 0) inv_out[blockIdx.x] = inv;
  for (int c = threadIdx.x; c < width; c += blockDim.x) {
    const T s = kRes ? sum_out[base + c] : x[base + c];
    const T n = static_cast<T>(static_cast<A>(s) * inv);
    y[base + c] = static_cast<T>(static_cast<A>(w[c]) * static_cast<A>(n));
  }
}

// ------------------------------------------------------------------ vectorized backward (persistent blocks)
// Block b owns rows b, b+grid, ... and keeps one dgamma partial per column in registers.
template <typename T, int PPT, bool kDr, bool kGamma>
__global__ void bwd_vec(const T* __restrict__ s, const float* __restrict__ inv, const T* __restrict__ w,
                        const T* __restrict__ dy, const T* __restrict__ dr_out, int rows, int width,
                        T* __restrict__ ds, float* __restrict__ partials) {
  constexpr int V = 16 / sizeof(T);
  __shared__ float shared[kWarp];
  const int packs = width / V;
  float wf[PPT][V], acc[PPT][V];
#pragma unroll
  for (int k = 0; k < PPT; ++k) {
    const int p = threadIdx.x + k * blockDim.x;
#pragma unroll
    for (int j = 0; j < V; ++j) {
      wf[k][j] = p < packs ? static_cast<float>(w[p * V + j]) : 0.f;
      acc[k][j] = 0.f;
    }
  }
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const size_t base = static_cast<size_t>(row) * width;
    const float iv = inv[row];
    Pack<T> sp[PPT], gp[PPT];
    float dot = 0.f;
#pragma unroll
    for (int k = 0; k < PPT; ++k) {
      const int p = threadIdx.x + k * blockDim.x;
      if (p < packs) {
        sp[k] = *reinterpret_cast<const Pack<T>*>(s + base + p * V);
        gp[k] = *reinterpret_cast<const Pack<T>*>(dy + base + p * V);
#pragma unroll
        for (int j = 0; j < V; ++j)
          dot += (static_cast<float>(sp[k].v[j]) * iv) * (static_cast<float>(gp[k].v[j]) * wf[k][j]);
      }
    }
    const float c = block_sum(dot, shared) / static_cast<float>(width);
#pragma unroll
    for (int k = 0; k < PPT; ++k) {
      const int p = threadIdx.x + k * blockDim.x;
      if (p < packs) {
        Pack<T> rp;
        if constexpr (kDr) rp = *reinterpret_cast<const Pack<T>*>(dr_out + base + p * V);
        Pack<T> o;
#pragma unroll
        for (int j = 0; j < V; ++j) {
          const float n = static_cast<float>(sp[k].v[j]) * iv;
          const float g = static_cast<float>(gp[k].v[j]);
          float v = iv * (g * wf[k][j] - n * c);
          if constexpr (kDr) v += static_cast<float>(rp.v[j]);
          o.v[j] = static_cast<T>(v);
          if constexpr (kGamma) acc[k][j] += g * n;
        }
        *reinterpret_cast<Pack<T>*>(ds + base + p * V) = o;
      }
    }
  }
  if constexpr (kGamma) {
#pragma unroll
    for (int k = 0; k < PPT; ++k) {
      const int p = threadIdx.x + k * blockDim.x;
      if (p < packs) {
#pragma unroll
        for (int j = 0; j < V; ++j) partials[static_cast<size_t>(blockIdx.x) * width + p * V + j] = acc[k][j];
      }
    }
  }
}

template <typename T, typename P>
__global__ void gamma_finish(const P* __restrict__ partials, int blocks, int width, T* __restrict__ dgamma) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= width) return;
  P sum = 0;
#pragma unroll 8
  for (int b = 0; b < blocks; ++b) sum += partials[static_cast<size_t>(b) * width + c];
  dgamma[c] = static_cast<T>(sum);
}

// ------------------------------------------------------------------ scalar backward fallback
template <typename T, bool kDr>
__global__ void bwd_scalar_rows(const T* s, const Acc<T>* inv, const T* w, const T* dy, const T* dr_out, int width,
                                T* ds) {
  using A = Acc<T>;
  __shared__ A shared[kWarp];
  const size_t base = static_cast<size_t>(blockIdx.x) * width;
  const A iv = inv[blockIdx.x];
  A dot = 0;
  for (int c = threadIdx.x; c < width; c += blockDim.x)
    dot += (static_cast<A>(s[base + c]) * iv) * (static_cast<A>(dy[base + c]) * static_cast<A>(w[c]));
  const A corr = block_sum(dot, shared) / static_cast<A>(width);
  for (int c = threadIdx.x; c < width; c += blockDim.x) {
    const A n = static_cast<A>(s[base + c]) * iv;
    A v = iv * (static_cast<A>(dy[base + c]) * static_cast<A>(w[c]) - n * corr);
    if constexpr (kDr) v += static_cast<A>(dr_out[base + c]);
    ds[base + c] = static_cast<T>(v);
  }
}

template <typename T>
__global__ void gamma_partials_scalar(const T* dy, const T* s, const Acc<T>* inv, int rows, int width, int tile_rows,
                                      Acc<T>* partials) {
  using A = Acc<T>;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= width) return;
  A sum = 0;
  for (int r = blockIdx.y * tile_rows; r < min(rows, (blockIdx.y + 1) * tile_rows); ++r)
    sum += static_cast<A>(dy[static_cast<size_t>(r) * width + c]) * (static_cast<A>(s[static_cast<size_t>(r) * width + c]) * inv[r]);
  partials[static_cast<size_t>(blockIdx.y) * width + c] = sum;
}

// ------------------------------------------------------------------ host side
bool aligned16(const at::Tensor& t) { return reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0; }

void check_float_types(const at::Tensor& t) {
  const auto d = t.scalar_type();
  TORCH_CHECK(d == at::kFloat || d == at::kHalf || d == at::kBFloat16 || d == at::kDouble,
              "rmsnorm supports float32, float16, bfloat16 and float64");
}

void check_2d(const at::Tensor& x, const at::Tensor& w) {
  check_float_types(x);
  TORCH_CHECK(x.is_cuda() && w.device() == x.device() && w.scalar_type() == x.scalar_type(),
              "expected CUDA tensors of one dtype on one device");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 1 && w.size(0) == x.size(1) && x.numel() > 0 &&
                  x.numel() <= INT_MAX - 1024 && x.is_contiguous() && w.is_contiguous(),
              "expected contiguous 2-D x and matching 1-D weight within the index limit");
}

struct Plan { int ppt; int threads; };
// Fewest packs per thread that keeps the block at <= 512 threads; widths beyond 8 packs * 512 use 1024.
bool vector_plan(const at::Tensor& x, const at::Tensor& w, Plan& plan, std::initializer_list<const at::Tensor*> others,
                 int min_ppt = 1) {
  const auto d = x.scalar_type();
  if (d == at::kDouble) return false;
  const int elem = static_cast<int>(x.element_size()), v = 16 / elem, width = static_cast<int>(x.size(1));
  if (width % v != 0 || !aligned16(x) || !aligned16(w)) return false;
  for (auto* t : others) if (t != nullptr && t->defined() && !aligned16(*t)) return false;
  const int packs = width / v;
  for (int ppt : {1, 2, 4, kMaxPacksPerThread}) {
    if (ppt < min_ppt) continue;
    const int threads = ((packs + ppt - 1) / ppt + kWarp - 1) / kWarp * kWarp;
    if (threads <= (ppt == kMaxPacksPerThread ? kMaxThreads : 512)) { plan = {ppt, std::max(threads, kWarp)}; return true; }
  }
  return false;
}

cudaStream_t stream_of(const at::Tensor& t) { return c10::cuda::getCurrentCUDAStream(t.get_device()).stream(); }

#define DISPATCH_T(scalar, NAME, ...)                                                         \
  [&] {                                                                                       \
    switch (scalar) {                                                                         \
      case at::kFloat: { using scalar_t = float; return __VA_ARGS__(); }                      \
      case at::kHalf: { using scalar_t = c10::Half; return __VA_ARGS__(); }                   \
      case at::kBFloat16: { using scalar_t = c10::BFloat16; return __VA_ARGS__(); }           \
      case at::kDouble: { using scalar_t = double; return __VA_ARGS__(); }                    \
      default: TORCH_CHECK(false, NAME ": unsupported dtype");                                \
    }                                                                                         \
  }()

template <typename T, bool kRes>
void launch_forward(const at::Tensor& x, const at::Tensor& res, const at::Tensor& w, at::Tensor& y, at::Tensor& s,
                    at::Tensor& inv, double eps, cudaStream_t stream) {
  const int rows = static_cast<int>(x.size(0)), width = static_cast<int>(x.size(1));
  Plan plan;
  const T* xp = x.const_data_ptr<T>();
  const T* rp = kRes ? res.const_data_ptr<T>() : nullptr;
  T* sp = kRes ? s.data_ptr<T>() : nullptr;
  if constexpr (!std::is_same_v<T, double>) {
    if (vector_plan(x, w, plan, {&res, &y, &s})) {
      auto go = [&](auto ppt_tag) {
        constexpr int PPT = decltype(ppt_tag)::value;
        fwd_vec<T, PPT, kRes><<<rows, plan.threads, 0, stream>>>(xp, rp, w.const_data_ptr<T>(), y.data_ptr<T>(), sp,
                                                                 inv.data_ptr<float>(), width, static_cast<float>(eps));
      };
      switch (plan.ppt) {
        case 1: go(std::integral_constant<int, 1>{}); break;
        case 2: go(std::integral_constant<int, 2>{}); break;
        case 4: go(std::integral_constant<int, 4>{}); break;
        default: go(std::integral_constant<int, 8>{}); break;
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }
  fwd_scalar<T, kRes><<<rows, 256, 0, stream>>>(xp, rp, w.const_data_ptr<T>(), y.data_ptr<T>(), sp,
                                                inv.data_ptr<Acc<T>>(), width, static_cast<Acc<T>>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor inverse_for(const at::Tensor& x) {
  return at::empty({x.size(0)}, x.options().dtype(x.scalar_type() == at::kDouble ? at::kDouble : at::kFloat));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> add_rms_norm_fwd(const at::Tensor& x, const at::Tensor& residual,
                                                               const at::Tensor& weight, double eps) {
  check_2d(x, weight);
  TORCH_CHECK(residual.sizes() == x.sizes() && residual.scalar_type() == x.scalar_type() &&
                  residual.device() == x.device() && residual.is_contiguous(),
              "residual must match x");
  TORCH_CHECK(std::isfinite(eps) && eps > 0, "invalid epsilon");
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = at::empty_like(x), s = at::empty_like(x), inv = inverse_for(x);
  DISPATCH_T(x.scalar_type(), "add_rms_norm", [&] {
    launch_forward<scalar_t, true>(x, residual, weight, y, s, inv, eps, stream_of(x));
  });
  return {y, s, inv};
}

// In-place inference variant: x <- rmsnorm(x + residual) * weight, residual <- x + residual. No autograd.
void add_rms_norm_inplace(at::Tensor& x, at::Tensor& residual, const at::Tensor& weight, double eps) {
  check_2d(x, weight);
  TORCH_CHECK(residual.sizes() == x.sizes() && residual.scalar_type() == x.scalar_type() &&
                  residual.device() == x.device() && residual.is_contiguous(),
              "residual must match x");
  TORCH_CHECK(std::isfinite(eps) && eps > 0, "invalid epsilon");
  TORCH_CHECK(x.data_ptr() != residual.data_ptr(), "x and residual must be distinct buffers");
  const c10::cuda::CUDAGuard guard(x.device());
  auto inv = inverse_for(x);
  DISPATCH_T(x.scalar_type(), "add_rms_norm_", [&] {
    launch_forward<scalar_t, true>(x, residual, weight, x, residual, inv, eps, stream_of(x));
  });
}

std::tuple<at::Tensor, at::Tensor> rms_norm_fwd(const at::Tensor& x, const at::Tensor& weight, double eps) {
  check_2d(x, weight);
  TORCH_CHECK(std::isfinite(eps) && eps > 0, "invalid epsilon");
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = at::empty_like(x), inv = inverse_for(x);
  at::Tensor none;
  DISPATCH_T(x.scalar_type(), "rms_norm", [&] {
    launch_forward<scalar_t, false>(x, x, weight, y, none, inv, eps, stream_of(x));
  });
  return {y, inv};
}

template <typename T, bool kDr, bool kGamma>
bool launch_bwd_vec(const at::Tensor& s, const at::Tensor& inv, const at::Tensor& w, const at::Tensor& dy,
                    const at::Tensor& dr, at::Tensor& ds, at::Tensor& dgamma, const Plan& plan, cudaStream_t stream) {
  const int rows = static_cast<int>(s.size(0)), width = static_cast<int>(s.size(1));
  auto go = [&](auto ppt_tag) -> bool {
    constexpr int PPT = decltype(ppt_tag)::value;
    auto kernel = bwd_vec<T, PPT, kDr, kGamma>;
    int active = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, plan.threads, 0));
    if (active == 0) return false;  // too many registers for this block size: caller retries with fewer threads
    // Grid depends only on rows, the device and the kernel: repeated calls reduce identically.
    const int max_grid = active * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int per_block = (rows + max_grid - 1) / max_grid;
    const int grid = (rows + per_block - 1) / per_block;
    at::Tensor partials;
    if constexpr (kGamma) partials = at::empty({grid, width}, s.options().dtype(at::kFloat));
    kernel<<<grid, plan.threads, 0, stream>>>(s.const_data_ptr<T>(), inv.const_data_ptr<float>(), w.const_data_ptr<T>(),
                                              dy.const_data_ptr<T>(), kDr ? dr.const_data_ptr<T>() : nullptr, rows,
                                              width, ds.data_ptr<T>(), kGamma ? partials.data_ptr<float>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if constexpr (kGamma) {
      gamma_finish<T, float><<<(width + 127) / 128, 128, 0, stream>>>(partials.const_data_ptr<float>(), grid, width,
                                                                       dgamma.data_ptr<T>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return true;
  };
  switch (plan.ppt) {
    case 1: return go(std::integral_constant<int, 1>{});
    case 2: return go(std::integral_constant<int, 2>{});
    case 4: return go(std::integral_constant<int, 4>{});
    default: return go(std::integral_constant<int, 8>{});
  }
}

template <typename T>
void launch_bwd(const at::Tensor& s, const at::Tensor& inv, const at::Tensor& w, const at::Tensor& dy,
                const at::Tensor& dr, at::Tensor& ds, at::Tensor& dgamma, bool need_gamma, cudaStream_t stream) {
  const int rows = static_cast<int>(s.size(0)), width = static_cast<int>(s.size(1));
  const bool has_dr = dr.defined();
  Plan plan;
  if constexpr (!std::is_same_v<T, double>) {
    for (int min_ppt = 1; min_ppt <= kMaxPacksPerThread && vector_plan(s, w, plan, {&dy, &dr, &ds}, min_ppt);
         min_ppt = plan.ppt * 2) {
      const bool ok = has_dr ? (need_gamma ? launch_bwd_vec<T, true, true>(s, inv, w, dy, dr, ds, dgamma, plan, stream)
                                           : launch_bwd_vec<T, true, false>(s, inv, w, dy, dr, ds, dgamma, plan, stream))
                             : (need_gamma ? launch_bwd_vec<T, false, true>(s, inv, w, dy, dr, ds, dgamma, plan, stream)
                                           : launch_bwd_vec<T, false, false>(s, inv, w, dy, dr, ds, dgamma, plan, stream));
      if (ok) return;
    }
  }
  using A = Acc<T>;
  const T* drp = has_dr ? dr.const_data_ptr<T>() : nullptr;
  if (has_dr) bwd_scalar_rows<T, true><<<rows, 256, 0, stream>>>(s.const_data_ptr<T>(), inv.const_data_ptr<A>(), w.const_data_ptr<T>(), dy.const_data_ptr<T>(), drp, width, ds.data_ptr<T>());
  else bwd_scalar_rows<T, false><<<rows, 256, 0, stream>>>(s.const_data_ptr<T>(), inv.const_data_ptr<A>(), w.const_data_ptr<T>(), dy.const_data_ptr<T>(), drp, width, ds.data_ptr<T>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (need_gamma) {
    constexpr int tile_rows = 32, threads = 128;
    const int tiles = (rows + tile_rows - 1) / tile_rows;
    auto partials = at::empty({tiles, width}, s.options().dtype(std::is_same_v<T, double> ? at::kDouble : at::kFloat));
    gamma_partials_scalar<T><<<dim3((width + threads - 1) / threads, tiles), threads, 0, stream>>>(
        dy.const_data_ptr<T>(), s.const_data_ptr<T>(), inv.const_data_ptr<A>(), rows, width, tile_rows, partials.data_ptr<A>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    gamma_finish<T, A><<<(width + threads - 1) / threads, threads, 0, stream>>>(partials.const_data_ptr<A>(), tiles, width, dgamma.data_ptr<T>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

std::tuple<at::Tensor, at::Tensor> rms_norm_bwd(const at::Tensor& s, const at::Tensor& inv, const at::Tensor& weight,
                                                const at::Tensor& dy, const std::optional<at::Tensor>& dr_out,
                                                bool need_gamma) {
  check_2d(s, weight);
  TORCH_CHECK(dy.sizes() == s.sizes() && dy.scalar_type() == s.scalar_type() && dy.device() == s.device(),
              "dy must match the saved activations");
  const auto dyc = dy.contiguous();
  at::Tensor dr;
  if (dr_out.has_value()) {
    TORCH_CHECK(dr_out->sizes() == s.sizes() && dr_out->scalar_type() == s.scalar_type() && dr_out->device() == s.device(),
                "dr_out must match the saved activations");
    dr = dr_out->contiguous();
  }
  TORCH_CHECK(inv.is_contiguous() && inv.numel() == s.size(0), "unexpected inverse");
  const c10::cuda::CUDAGuard guard(s.device());
  auto ds = at::empty_like(s);
  auto dgamma = need_gamma ? at::empty_like(weight) : at::zeros({0}, weight.options());
  DISPATCH_T(s.scalar_type(), "rms_norm_bwd", [&] {
    launch_bwd<scalar_t>(s, inv, weight, dyc, dr, ds, dgamma, need_gamma, stream_of(s));
  });
  return {ds, dgamma};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("add_rms_norm_fwd", &add_rms_norm_fwd);
  m.def("add_rms_norm_inplace", &add_rms_norm_inplace);
  m.def("rms_norm_fwd", &rms_norm_fwd);
  m.def("rms_norm_bwd", &rms_norm_bwd);
}
