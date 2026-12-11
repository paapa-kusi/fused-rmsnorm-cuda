# Current work

The active tree retains the PyTorch package, training and comparison work, and
one static chart for the historical T4 measurement. The previous tree is available
at `7c5f851` and locally at `archive/pre-wheel-evidence`.

The first L4 SmolLM2 run failed its BF16 gradient gate at 1 of 17,280 norm-weight
entries. Capture the three arm values on the pinned starting batch before
changing arithmetic. A wheel result requires real CUDA parity, opcheck,
full-graph compilation, replay, matched L4 comparisons and model training.
