#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <type_traits>
#include <torch/extension.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace {
constexpr int threads = 256;
constexpr int warp_width = 32;
constexpr int warps_per_block = threads / warp_width;
constexpr int pack_width = 8;
constexpr int pack_alignment = pack_width * sizeof(__half);
static_assert(threads % warp_width == 0 && warps_per_block <= warp_width);

__device__ __forceinline__ __half rounded_add(__half x, __half residual) {
  return __float2half_rn(__half2float(x) + __half2float(residual));
}

__device__ __forceinline__ __half normalized(__half residual, float inv, __half weight) {
  return __float2half_rn(__half2float(residual) * inv * __half2float(weight));
}

__device__ __forceinline__ float warp_sum(float sum) {
#pragma unroll
  for (int offset = warp_width / 2; offset > 0; offset /= 2) {
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  }
  return sum;
}

__device__ __forceinline__ float inverse_rms(float partial, int width, float epsilon) {
  __shared__ float warp_totals[warps_per_block];
  const int lane = threadIdx.x % warp_width;
  const int warp = threadIdx.x / warp_width;
  const float warp_total = warp_sum(partial);
  if (lane == 0) {
    warp_totals[warp] = warp_total;
  }
  __syncthreads();

  if (warp == 0) {
    const float block_total = warp_sum(lane < warps_per_block ? warp_totals[lane] : 0.0f);
    if (lane == 0) {
      warp_totals[0] = rsqrtf(block_total / width + epsilon);
    }
  }
  __syncthreads();
  return warp_totals[0];
}

template <typename Storage>
__device__ __forceinline__ float widen(Storage value) {
  if constexpr (std::is_same_v<Storage, __nv_bfloat16>) return __bfloat162float(value);
  else return __half2float(value);
}

template <typename Storage>
__device__ __forceinline__ Storage narrow(float value) {
  if constexpr (std::is_same_v<Storage, __nv_bfloat16>) return __float2bfloat16_rn(value);
  else return __float2half_rn(value);
}

template <typename Storage>
__device__ __forceinline__ void scalar_shuffle(Storage* x, Storage* residual, const Storage* weight,
                            int width, float epsilon) {
  const int row = static_cast<int>(blockIdx.x) * width;
  float partial = 0.0f;
  for (int column = threadIdx.x; column < width; column += threads) {
    const int index = row + column;
    const auto value = narrow<Storage>(widen(x[index]) + widen(residual[index]));
    residual[index] = value;
    const float fp = widen(value);
    partial += fp * fp;
  }

  const float inv = inverse_rms(partial, width, epsilon);
  for (int column = threadIdx.x; column < width; column += threads) {
    const int index = row + column;
    x[index] = narrow<Storage>(widen(residual[index]) * inv * widen(weight[column]));
  }
}

__global__ void shuffle_rms(__half* x, __half* residual, const __half* weight, int width, float epsilon) {
  scalar_shuffle(x, residual, weight, width, epsilon);
}

__global__ void shuffle_bf16(__nv_bfloat16* x, __nv_bfloat16* residual, const __nv_bfloat16* weight,
                            int width, float epsilon) {
  scalar_shuffle(x, residual, weight, width, epsilon);
}

struct Pack {
  std::uint32_t words[pack_alignment / sizeof(std::uint32_t)];
};

// Aligned global instructions avoid aliasing FP16 array storage as a wider C++ type.
__device__ __forceinline__ Pack load_pack(const __half* pointer) {
  Pack pack;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(pack.words[0]), "=r"(pack.words[1]), "=r"(pack.words[2]), "=r"(pack.words[3])
               : "l"(__cvta_generic_to_global(pointer)) : "memory");
  return pack;
}

__device__ __forceinline__ void store_pack(__half* pointer, Pack pack) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
               : : "l"(__cvta_generic_to_global(pointer)), "r"(pack.words[0]), "r"(pack.words[1]),
                   "r"(pack.words[2]), "r"(pack.words[3]) : "memory");
}

__device__ __forceinline__ __half low_half(std::uint32_t word) {
  return __ushort_as_half(static_cast<unsigned short>(word));
}

__device__ __forceinline__ __half high_half(std::uint32_t word) {
  return __ushort_as_half(static_cast<unsigned short>(word >> 16));
}

__device__ __forceinline__ std::uint32_t pack_pair(__half low, __half high) {
  return __half_as_ushort(low) | (static_cast<std::uint32_t>(__half_as_ushort(high)) << 16);
}

template <int width>
__global__ void vector_rms(__half* x, __half* residual, const __half* weight, float epsilon) {
  static_assert(width % (threads * pack_width) == 0);
  constexpr int packs_per_thread = width / (threads * pack_width);
  const int row = static_cast<int>(blockIdx.x) * width;
  const int first_column = threadIdx.x * pack_width;
  Pack rounded[packs_per_thread];
  float partial = 0.0f;

#pragma unroll
  for (int i = 0; i < packs_per_thread; ++i) {
    const int index = row + first_column + i * threads * pack_width;
    const Pack input = load_pack(x + index);
    const Pack initial_residual = load_pack(residual + index);
#pragma unroll
    for (int pair = 0; pair < pack_width / 2; ++pair) {
      const __half low = rounded_add(low_half(input.words[pair]), low_half(initial_residual.words[pair]));
      const __half high = rounded_add(high_half(input.words[pair]), high_half(initial_residual.words[pair]));
      rounded[i].words[pair] = pack_pair(low, high);
      const float low_fp = __half2float(low);
      const float high_fp = __half2float(high);
      partial += low_fp * low_fp;
      partial += high_fp * high_fp;
    }
    store_pack(residual + index, rounded[i]);
  }

  const float inv = inverse_rms(partial, width, epsilon);
#pragma unroll
  for (int i = 0; i < packs_per_thread; ++i) {
    const int column = first_column + i * threads * pack_width;
    const Pack gamma = load_pack(weight + column);
    Pack output;
#pragma unroll
    for (int pair = 0; pair < pack_width / 2; ++pair) {
      const __half low = normalized(low_half(rounded[i].words[pair]), inv, low_half(gamma.words[pair]));
      const __half high = normalized(high_half(rounded[i].words[pair]), inv, high_half(gamma.words[pair]));
      output.words[pair] = pack_pair(low, high);
    }
    store_pack(x + row + column, output);
  }
}

bool spans_overlap(std::uintptr_t first, std::uintptr_t first_bytes,
                   std::uintptr_t second, std::uintptr_t second_bytes) {
  // Subtract in address order so checking a span never constructs an overflowing end address.
  return first <= second ? second - first < first_bytes : first - second < second_bytes;
}

bool pack_aligned(std::uintptr_t address) {
  return address % pack_alignment == 0;
}

}  // namespace

const char* residual_rms_candidate(torch::Tensor x, torch::Tensor residual, torch::Tensor weight,
                                   double epsilon, const std::string& variant) {
  TORCH_CHECK(variant == "shuffle" || variant == "vector", "expected variant 'shuffle' or 'vector'");
  TORCH_CHECK(x.is_cuda() && residual.device() == x.device() && weight.device() == x.device(),
              "expected one common CUDA device");
  const auto dtype = x.scalar_type();
  TORCH_CHECK((dtype == at::kHalf || dtype == at::kBFloat16) &&
                  residual.scalar_type() == dtype && weight.scalar_type() == dtype, "expected matching FP16 or BF16");
  TORCH_CHECK(dtype != at::kBFloat16 || variant == "shuffle", "BF16 requires the scalar shuffle variant");
  TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() && weight.is_contiguous(),
              "expected contiguous tensors");
  // Leave room for the last scalar loop increment as well as the largest element index.
  TORCH_CHECK(x.dim() == 2 && x.sizes() == residual.sizes() && weight.dim() == 1 &&
                  x.size(1) == weight.size(0) && x.numel() > 0 && x.numel() <= INT_MAX - threads,
              "expected compatible nonempty tensors within the index limit");
  TORCH_CHECK(!x.is_alias_of(residual) && !x.is_alias_of(weight) && !residual.is_alias_of(weight),
              "expected independent input, residual, and weight storage");
  TORCH_CHECK(epsilon > 0 && epsilon <= std::numeric_limits<float>::max(), "invalid epsilon");
  const float eps = static_cast<float>(epsilon);
  TORCH_CHECK(eps > 0, "invalid epsilon");

  const c10::cuda::CUDAGuard guard(x.device());
  auto* xp = x.data_ptr();
  auto* rp = residual.data_ptr();
  const auto* wp = weight.data_ptr();
  const auto x_address = reinterpret_cast<std::uintptr_t>(xp);
  const auto r_address = reinterpret_cast<std::uintptr_t>(rp);
  const auto weight_address = reinterpret_cast<std::uintptr_t>(wp);
  // Distinct zero-copy tensor wrappers can refer to overlapping ranges of the same allocation.
  const auto activation_bytes = static_cast<std::uintptr_t>(x.numel()) * sizeof(__half);
  const auto weight_bytes = static_cast<std::uintptr_t>(weight.numel()) * sizeof(__half);
  TORCH_CHECK(!spans_overlap(x_address, activation_bytes, r_address, activation_bytes) &&
                  !spans_overlap(x_address, activation_bytes, weight_address, weight_bytes) &&
                  !spans_overlap(r_address, activation_bytes, weight_address, weight_bytes),
              "expected independent input, residual, and weight with nonoverlapping CUDA address spans");

  const int width = static_cast<int>(x.size(1));
  const int rows = static_cast<int>(x.size(0));
  const bool use_vector = variant == "vector" && (width == 4096 || width == 8192) &&
                          pack_aligned(x_address) && pack_aligned(r_address) && pack_aligned(weight_address);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
  if (dtype == at::kBFloat16) {
    shuffle_bf16<<<rows, threads, 0, stream>>>(static_cast<__nv_bfloat16*>(xp),
        static_cast<__nv_bfloat16*>(rp), static_cast<const __nv_bfloat16*>(wp), width, eps);
  } else if (!use_vector) {
    shuffle_rms<<<rows, threads, 0, stream>>>(static_cast<__half*>(xp),
        static_cast<__half*>(rp), static_cast<const __half*>(wp), width, eps);
  } else if (width == 4096) {
    vector_rms<4096><<<rows, threads, 0, stream>>>(static_cast<__half*>(xp),
        static_cast<__half*>(rp), static_cast<const __half*>(wp), eps);
  } else {
    vector_rms<8192><<<rows, threads, 0, stream>>>(static_cast<__half*>(xp),
        static_cast<__half*>(rp), static_cast<const __half*>(wp), eps);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return use_vector ? "vector" : "shuffle";
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("run", &residual_rms_candidate, pybind11::arg("x"), pybind11::arg("r"),
             pybind11::arg("weight"), pybind11::arg("eps"), pybind11::arg("variant"),
             "Update FP16 or BF16 x and residual in-place and return the selected CUDA implementation.");
}
