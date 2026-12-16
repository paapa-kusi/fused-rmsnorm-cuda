#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

python -m pip wheel --no-deps "$root" --wheel-dir "$tmp"
python -m venv --system-site-packages "$tmp/env"
"$tmp/env/bin/python" -m pip install --no-deps "$tmp"/fused_rmsnorm_cuda-*.whl
cd "$tmp"

"$tmp/env/bin/python" -I - <<'PY'
import sys
from pathlib import Path

import torch
import fused_rmsnorm_cuda as frn

module = Path(frn.__file__).resolve()
assert module.is_relative_to(Path(sys.prefix).resolve())
assert module.with_name("kernels.cu").is_file()
g = torch.Generator().manual_seed(3)
tensors = tuple(torch.randn(shape, dtype=torch.float64, generator=g, requires_grad=True)
                for shape in ((2, 7), (2, 7), (7,)))
assert torch.autograd.gradcheck(frn.add_rms_norm, tensors)
x, r, w = tensors
y, total = frn.add_rms_norm(x, r, w, 1e-6)
torch.testing.assert_close(total, x + r)
torch.testing.assert_close(y, total * (total.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w)
assert callable(frn.patch_rms_norm)
print("Installed wheel: CPU forward, gradcheck and bundled CUDA source passed.")
PY
