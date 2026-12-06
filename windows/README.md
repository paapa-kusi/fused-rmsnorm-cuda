# Windows RTX 2070 FP16 benchmark

This is the native Windows path. It needs an NVIDIA RTX 2070 (Turing, sm_75),
CUDA nvcc (verified with 12.8.93) and MSVC x64. It does **not** need Colab,
PyTorch, vLLM or administrator access. Use an x64 Native Tools Command Prompt and
put your CUDA toolkit's bin directory on PATH:

```bat
nvcc -std=c++17 -O3 -arch=sm_75 windows\rmsnorm_win_fp16.cu -o rmsnorm_win_fp16.exe
rmsnorm_win_fp16.exe > timings.csv 2> metadata.txt
```

Only use fresh output filenames. For a three-process capture, run twice more
with timings-2.csv/metadata-2.txt and timings-3.csv/metadata-3.txt, then run
`python windows/summarize.py <capture-directory>`.

Both CUDA implementations update the same two FP16 inputs in place: residual
becomes the FP16 sum, input becomes the normalized, weighted result. The
reference accumulates the squares independently on CPU. Both GPU outputs are
checked in eager and CUDA Graph mode at the first and last operation of each
batch. Each timed batch uses 16 independent input pairs; resets and graph
creation occur outside the timed region. Order alternates within a mode.
Times are CUDA-event intervals on a single stream, not host-facing request
latency or hardware-counter measurements.

[Raw capture and summary](../evidence/rtx2070-win-fp16-2026-12-03/summary.json):
three sequential Windows processes, 12 shapes, 1,728 timings and 288 checked
output pairs. Fusion won 36/36 eager and 28/36 graph shape/capture comparisons.
The median split/fused ratio across comparisons was 1.69× eager and 1.21× graph.
The worst graph ratio was 0.74×: fusion was slower in that case. This project
does not claim a win against external libraries or end-to-end serving.
The older Windows FP32 benchmark and optional Linux L4 comparator are separate
protocols; never pool their timing samples with these.
