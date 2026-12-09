# NVIDIA L4 preflight, 2026-12-09 UTC

One approved Colab L4 session loaded PyTorch 2.14.1+cu130 and reported compute capability 8.9 with NVIDIA driver 580.82.07 and nvcc 13.0.88. `ncu` was found. Ninja was absent from PATH at inventory time.

The capture stopped at virtual environment creation. Python's `venv` invoked `ensurepip --upgrade --default-pip`, which exited 1. The archive contains the original remote preflight records and no timing rows. The CUDA extension, correctness tests, benchmark, Nsight profile, and vendored vLLM comparison were never reached.

The runtime was stopped and the provider reported no active sessions. The displayed balance was 798.85 compute units before and after the attempt. The source manifest identifies candidate `7cad2ac` and the exact files staged on the VM.

The launcher now creates its isolated environment with `--without-pip --system-site-packages` and explicitly probes the inherited pip before installing dependencies. The updated capture validator also requires successful GPU test and benchmark stage records, since the original CLI returned zero despite the remote Python exception. These changes were checked locally. A new allocation would be needed to validate them on Colab.
