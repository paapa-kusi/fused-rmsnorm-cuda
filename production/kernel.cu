#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <climits>
#include <cmath>

namespace {
constexpr int threads = 256;
__device__ __half rounded_add(__half x, __half r) {
  return __float2half_rn(__half2float(x) + __half2float(r));
}
__global__ void add_residual(const __half* x, __half* r, int size) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < size) r[index] = rounded_add(x[index], r[index]);
}
template <bool fused>
__global__ void rms(__half* x, __half* r, const __half* weight, int width,
                    float epsilon) {
  __shared__ float reduction[threads];
  int row = blockIdx.x * width;
  int t = threadIdx.x;
  float partial = 0.0f;
  for (int c = t; c < width; c += threads) {
    int i = row + c;
    __half value = r[i];
    if (fused) {
      value = rounded_add(x[i], value);
      r[i] = value;
    }
    float fp = __half2float(value);
    partial += fp * fp;
  }
  reduction[t] = partial;
  __syncthreads();
  for (int offset = threads / 2; offset > 0; offset /= 2) {
    if (t < offset) reduction[t] += reduction[t + offset];
    __syncthreads();
  }
  float inv = rsqrtf(reduction[0] / width + epsilon);
  for (int c = t; c < width; c += threads) {
    int i = row + c;
    x[i] = __float2half_rn(__half2float(r[i]) * inv * __half2float(weight[c]));
  }
}
}

void residual_rms(torch::Tensor x, torch::Tensor residual, torch::Tensor weight,
                  double epsilon, bool fused) {
  TORCH_CHECK(x.is_cuda() && residual.device() == x.device() && weight.device() == x.device(),
              "expected one common CUDA device");
  TORCH_CHECK(x.scalar_type() == at::kHalf && residual.scalar_type() == at::kHalf &&
              weight.scalar_type() == at::kHalf, "expected FP16");
  TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() && weight.is_contiguous(),
              "expected contiguous tensors");
  TORCH_CHECK(x.dim() == 2 && x.sizes() == residual.sizes() && weight.dim() == 1 &&
              x.size(1) == weight.size(0) && x.numel() > 0 && x.numel() <= INT_MAX - threads,
              "expected compatible nonempty tensors");
  TORCH_CHECK(!x.is_alias_of(residual) && !x.is_alias_of(weight) && !residual.is_alias_of(weight),
              "expected independent input, residual, and weight storage");
  TORCH_CHECK(std::isfinite(epsilon) && epsilon > 0 && std::isfinite(static_cast<float>(epsilon)) &&
              static_cast<float>(epsilon) > 0, "invalid epsilon");
  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
  __half* xp = reinterpret_cast<__half*>(x.data_ptr<at::Half>());
  __half* rp = reinterpret_cast<__half*>(residual.data_ptr<at::Half>());
  const __half* wp = reinterpret_cast<const __half*>(weight.data_ptr<at::Half>());
  int width = static_cast<int>(x.size(1));
  int rows = static_cast<int>(x.size(0));
  if (fused) {
    rms<true><<<rows, threads, 0, stream>>>(xp, rp, wp, width, epsilon);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    int count = rows * width;
    add_residual<<<(count + threads - 1) / threads, threads, 0, stream>>>(xp, rp, count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    rms<false><<<rows, threads, 0, stream>>>(xp, rp, wp, width, epsilon);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("run", &residual_rms, "In-place FP16 residual add and RMSNorm (CUDA)");
}
