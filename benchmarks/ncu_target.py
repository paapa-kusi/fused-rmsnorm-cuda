"""Launch the installed wheel's forward kernel at each hidden size, for Nsight Compute to profile.

    ncu --target-processes all -k regex:fwd_vec --metrics dram__bytes_read.sum,dram__bytes_write.sum,\
gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed -f -o OUT python ncu_target.py

Each size runs one warmup call and one profiled call; ncu skips the warmup with --launch-skip.
"""
import sys

import torch

import fused_rmsnorm_cuda as frn

rows = 8192
frn.load_cuda()
evict = torch.zeros(192 * 1024 * 1024, device="cuda", dtype=torch.uint8)
for hidden in (1024, 2048, 4096, 5120, 8192):
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    r = torch.randn_like(x)
    w = torch.rand(hidden, device="cuda", dtype=torch.bfloat16) + 0.5
    for _ in range(2):
        evict.add_(1)
        frn.add_rms_norm(x, r, w, 1e-6)
    torch.cuda.synchronize()
print("launched", file=sys.stderr)
