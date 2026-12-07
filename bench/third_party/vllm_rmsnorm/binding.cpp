#include <ATen/MemoryOverlap.h>
#include <ATen/core/Tensor.h>
#include <torch/library.h>

#include <cmath>
#include <limits>

void fused_add_rms_norm(at::Tensor& input, at::Tensor& residual,
                        at::Tensor& weight, double epsilon);

namespace {

void run(at::Tensor input, at::Tensor residual, at::Tensor weight, double epsilon) {
  TORCH_CHECK(input.is_cuda() && input.device() == residual.device() &&
                  input.device() == weight.device(),
              "expected all tensors on the same CUDA device");
  TORCH_CHECK(input.scalar_type() == at::kHalf && residual.scalar_type() == at::kHalf &&
                  weight.scalar_type() == at::kHalf,
              "expected FP16 storage");
  TORCH_CHECK(input.dim() == 2 && residual.sizes() == input.sizes() &&
                  weight.dim() == 1 && weight.numel() == input.size(1) &&
                  (input.size(1) == 4096 || input.size(1) == 8192) &&
                  input.numel() > 0 &&
                  input.numel() <= std::numeric_limits<int>::max(),
              "expected matching [rows, 4096 or 8192] and [width] tensors");
  TORCH_CHECK(input.is_contiguous() && residual.is_contiguous() &&
                  weight.is_contiguous(),
              "expected contiguous tensors");
  TORCH_CHECK(!input.requires_grad() && !residual.requires_grad() &&
                  !weight.requires_grad(),
              "this benchmark binding supports forward only");
  TORCH_CHECK(std::isfinite(epsilon) && static_cast<float>(epsilon) > 0 &&
                  epsilon <= std::numeric_limits<float>::max(),
              "expected positive finite FP32 epsilon");
  at::assert_no_overlap(input, residual);
  at::assert_no_overlap(input, weight);
  at::assert_no_overlap(residual, weight);
  fused_add_rms_norm(input, residual, weight, epsilon);
}

}  // namespace

TORCH_LIBRARY(rmsnorm_vllm_0201_sm75, library) {
  library.def("fused_add_rms_norm(Tensor(a!) input, Tensor(b!) residual, "
              "Tensor weight, float epsilon) -> ()");
}

TORCH_LIBRARY_IMPL(rmsnorm_vllm_0201_sm75, CUDA, library) {
  library.impl("fused_add_rms_norm", &run);
}
