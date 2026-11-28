# anderson-bench report

Date: 2026-11-28. Source: `results/summary.md`, `summarize.py`.

## Goal

Test if the update rules `anderson` and `lbfgs_m` find `F(Z) = dZ = 0` faster, or with less memory, than the plain step.
Test if a smaller force residual gives better link prediction or better `rho`.

## Setup

- Graph: Cora (n = 2,708), 64 dims, pair policies `walk` and `nbr_walk`. ONE graph.
- Seeds 42, 43, 44. 200 epochs. Quality read at epochs 50, 100, 150, 200. Values are mean ± std (ddof=1) over 3 seeds.
- Methods: `forcedirected` (plain step, `random_drop_rate` 0.5, production), `sqn_old`, `lbfgs_m`, `anderson` (the last three: `random_drop_rate` 0). `lbfgs_m` on `nbr_walk` is a CONTROL: its precondition (gradient field) fails.
- Link prediction: protocol `fodiwalk_dist` (AUC, F1). `rho`: Spearman of Euclidean Z distance against BFS hop distance, `metrology_h` settings (200 sources, 20,000 pairs requested, min hop 2; about 16,700 pairs scored).
- Force RMS: full force, logged every 10 epochs. Target for "epochs to target" is the `forcedirected` RMS at epoch 200 (same seed).

## Results

Cora, seeds [42, 43, 44], 64 dims, 200 epochs. Values: mean ± std (n=3, ddof=1).

### Table 1. Duration

Ratio = per-seed ms/epoch over `forcedirected` ms/epoch of the same seed. Target = `forcedirected` RMS force at epoch 200 of the same seed. Seconds to target = epoch x ms/epoch.

#### pairs = walk

| method | ms/epoch | total s (200 ep) | ratio to forcedirected | epochs to target | s to target |
|---|---|---|---|---|---|
| forcedirected | 7.38 ± 0.06 | 2.69 ± 0.07 | 1.00 ± 0.00 | 200 ± 0 | 1.48 ± 0.01 |
| sqn_old | 11.07 ± 0.27 | 3.36 ± 0.13 | 1.50 ± 0.03 | 47 ± 6 | 0.52 ± 0.05 |
| lbfgs_m | 12.94 ± 1.98 | 3.65 ± 0.51 | 1.75 ± 0.26 | 50 ± 0 | 0.65 ± 0.10 |
| anderson | 11.43 ± 0.71 | 3.21 ± 0.11 | 1.55 ± 0.09 | 40 ± 0 | 0.46 ± 0.03 |

#### pairs = nbr_walk

| method | ms/epoch | total s (200 ep) | ratio to forcedirected | epochs to target | s to target |
|---|---|---|---|---|---|
| forcedirected | 15.17 ± 1.84 | 4.27 ± 0.35 | 1.00 ± 0.00 | 200 ± 0 | 3.03 ± 0.37 |
| sqn_old | 19.38 ± 1.11 | 4.93 ± 0.27 | 1.30 ± 0.23 | 65 ± 7 (2/3 seeds) | 1.26 ± 0.24 (2/3 seeds) |
| lbfgs_m (CONTROL) | 20.58 ± 0.72 | 5.27 ± 0.12 | 1.37 ± 0.18 | not reached | not reached |
| anderson | 17.97 ± 0.25 | 4.59 ± 0.04 | 1.20 ± 0.15 | 40 ± 0 | 0.72 ± 0.01 |

### Table 2. Memory

Process RSS on Cora is dominated by the libraries (JAX runtime), not by the rule state.

#### pairs = walk

| method | rule state arrays | state MB (Cora) | projected state GB (n=1,134,890 x 64) | peak RSS MB |
|---|---|---|---|---|
| forcedirected | 0 | 0.00 ± 0.00 | 0.000 ± 0.000 | 560 ± 4 |
| sqn_old | 8 | 5.55 ± 0.00 | 2.324 ± 0.000 | 560 ± 36 |
| lbfgs_m | 8 | 5.55 ± 0.00 | 2.324 ± 0.000 | 580 ± 5 |
| anderson | 8 | 5.55 ± 0.00 | 2.324 ± 0.000 | 564 ± 15 |

#### pairs = nbr_walk

| method | rule state arrays | state MB (Cora) | projected state GB (n=1,134,890 x 64) | peak RSS MB |
|---|---|---|---|---|
| forcedirected | 0 | 0.00 ± 0.00 | 0.000 ± 0.000 | 499 ± 7 |
| sqn_old | 8 | 5.55 ± 0.00 | 2.324 ± 0.000 | 513 ± 4 |
| lbfgs_m (CONTROL) | 8 | 5.55 ± 0.00 | 2.324 ± 0.000 | 531 ± 3 |
| anderson | 8 | 5.55 ± 0.00 | 2.324 ± 0.000 | 555 ± 3 |

### Table 3. Quality

Diff = per-seed value minus `forcedirected` value at the same epoch and seed.

#### pairs = walk

| method | epoch | AUC | AUC diff | F1 | F1 diff | rho | rho diff | final RMS force |
|---|---|---|---|---|---|---|---|---|
| forcedirected | 100 | 0.9951 ± 0.0008 | - | 0.9696 ± 0.0038 | - | 0.7885 ± 0.0144 | - |  |
|  | 150 | 0.9949 ± 0.0013 | - | 0.9693 ± 0.0041 | - | 0.7813 ± 0.0125 | - |  |
|  | 200 | 0.9943 ± 0.0018 | - | 0.9690 ± 0.0051 | - | 0.7784 ± 0.0112 | - | 0.928 ± 0.020 |
| sqn_old | 100 | 0.9937 ± 0.0018 | -0.0014 ± 0.0011 | 0.9683 ± 0.0072 | -0.0012 ± 0.0034 | 0.7653 ± 0.0097 | -0.0232 ± 0.0048 |  |
|  | 150 | 0.9934 ± 0.0025 | -0.0015 ± 0.0011 | 0.9666 ± 0.0076 | -0.0027 ± 0.0036 | 0.7650 ± 0.0102 | -0.0163 ± 0.0029 |  |
|  | 200 | 0.9936 ± 0.0020 | -0.0007 ± 0.0005 | 0.9674 ± 0.0055 | -0.0016 ± 0.0006 | 0.7650 ± 0.0104 | -0.0134 ± 0.0016 | 0.034 ± 0.011 |
| lbfgs_m | 100 | 0.9936 ± 0.0021 | -0.0015 ± 0.0014 | 0.9669 ± 0.0063 | -0.0026 ± 0.0026 | 0.7659 ± 0.0100 | -0.0226 ± 0.0045 |  |
|  | 150 | 0.9934 ± 0.0024 | -0.0015 ± 0.0012 | 0.9680 ± 0.0068 | -0.0013 ± 0.0027 | 0.7651 ± 0.0104 | -0.0162 ± 0.0028 |  |
|  | 200 | 0.9932 ± 0.0019 | -0.0011 ± 0.0011 | 0.9683 ± 0.0072 | -0.0007 ± 0.0021 | 0.7650 ± 0.0102 | -0.0134 ± 0.0019 | 0.036 ± 0.008 |
| anderson | 100 | 0.9936 ± 0.0025 | -0.0015 ± 0.0018 | 0.9668 ± 0.0057 | -0.0028 ± 0.0019 | 0.7662 ± 0.0101 | -0.0223 ± 0.0045 |  |
|  | 150 | 0.9937 ± 0.0025 | -0.0012 ± 0.0011 | 0.9676 ± 0.0074 | -0.0018 ± 0.0034 | 0.7651 ± 0.0104 | -0.0162 ± 0.0029 |  |
|  | 200 | 0.9934 ± 0.0020 | -0.0009 ± 0.0002 | 0.9665 ± 0.0073 | -0.0025 ± 0.0023 | 0.7650 ± 0.0104 | -0.0134 ± 0.0018 | 0.011 ± 0.000 |

#### pairs = nbr_walk

| method | epoch | AUC | AUC diff | F1 | F1 diff | rho | rho diff | final RMS force |
|---|---|---|---|---|---|---|---|---|
| forcedirected | 100 | 0.9959 ± 0.0016 | - | 0.9708 ± 0.0059 | - | 0.4480 ± 0.0349 | - |  |
|  | 150 | 0.9965 ± 0.0012 | - | 0.9737 ± 0.0063 | - | 0.4976 ± 0.0340 | - |  |
|  | 200 | 0.9964 ± 0.0013 | - | 0.9746 ± 0.0046 | - | 0.5392 ± 0.0335 | - | 1.293 ± 0.026 |
| sqn_old | 100 | 0.9962 ± 0.0013 | 0.0003 ± 0.0008 | 0.9759 ± 0.0056 | 0.0050 ± 0.0012 | 0.8212 ± 0.0066 | 0.3732 ± 0.0298 |  |
|  | 150 | 0.9963 ± 0.0010 | -0.0002 ± 0.0011 | 0.9709 ± 0.0068 | -0.0028 ± 0.0021 | 0.8184 ± 0.0019 | 0.3208 ± 0.0351 |  |
|  | 200 | 0.9964 ± 0.0012 | 0.0000 ± 0.0009 | 0.9747 ± 0.0039 | 0.0001 ± 0.0014 | 0.8164 ± 0.0043 | 0.2772 ± 0.0355 | 2.621 ± 0.984 |
| lbfgs_m (CONTROL) | 100 | 0.9968 ± 0.0009 | 0.0008 ± 0.0019 | 0.9767 ± 0.0031 | 0.0058 ± 0.0039 | 0.8215 ± 0.0053 | 0.3735 ± 0.0325 |  |
|  | 150 | 0.9960 ± 0.0009 | -0.0005 ± 0.0018 | 0.9716 ± 0.0079 | -0.0021 ± 0.0041 | 0.8175 ± 0.0040 | 0.3199 ± 0.0363 |  |
|  | 200 | 0.9939 ± 0.0021 | -0.0025 ± 0.0009 | 0.9696 ± 0.0069 | -0.0050 ± 0.0023 | 0.8159 ± 0.0057 | 0.2767 ± 0.0376 | 3.324 ± 1.535 |
| anderson | 100 | 0.9971 ± 0.0013 | 0.0012 ± 0.0005 | 0.9768 ± 0.0049 | 0.0059 ± 0.0019 | 0.7778 ± 0.0090 | 0.3298 ± 0.0349 |  |
|  | 150 | 0.9970 ± 0.0013 | 0.0005 ± 0.0010 | 0.9773 ± 0.0059 | 0.0036 ± 0.0040 | 0.8039 ± 0.0074 | 0.3063 ± 0.0358 |  |
|  | 200 | 0.9970 ± 0.0009 | 0.0007 ± 0.0004 | 0.9766 ± 0.0042 | 0.0021 ± 0.0025 | 0.8116 ± 0.0059 | 0.2724 ± 0.0353 | 0.358 ± 0.022 |

Epoch 50 rows are in `results/summary.md`. They carry no quality claim.

## What the data shows

- Table 1, `walk`: `anderson`, `sqn_old` and `lbfgs_m` reach the `forcedirected` 200-epoch RMS at epoch 40 to 50, against 200. Time to target is 0.46 s (`anderson`) against 1.48 s. All three cost 1.5x to 1.75x per epoch.
- Table 1, `nbr_walk`: `anderson` reaches the target at epoch 40 in 0.72 s, against 3.03 s. Cost per epoch is 1.20x. Epoch time of `forcedirected` varies with seed (15.17 ± 1.84 ms).
- Table 3, `walk`, epochs 100 to 200: the three rules end with RMS 0.011 to 0.036 against 0.928. Their `rho` is LOWER than `forcedirected` (diff -0.013 to -0.023, larger than the diff std). AUC diffs are -0.0007 to -0.0015, inside the seed std. The lower residual does NOT give a better score here.
- Table 3, `nbr_walk`, `rho` at epoch 200: `anderson` 0.812, `sqn_old` 0.816, `lbfgs_m` control 0.816, against 0.539. The diff (+0.27 to +0.28) is about 8 times its std. `forcedirected` `rho` is still rising at epoch 200 (0.448, 0.498, 0.539).
- Table 3, `nbr_walk`: `anderson` has the lowest final RMS of the three rules (0.358 against 2.6 and 3.3) but no higher `rho`. Residual order does not give `rho` order.
- Table 3, `nbr_walk` AUC: `anderson` diffs are +0.0005 to +0.0012, inside the 0.03 limit. F1 diffs at epoch 200 are inside the std.
- Table 1, `nbr_walk`, `sqn_old`: reaches the target in 2 of 3 seeds, yet its final RMS (2.62 ± 0.98) is above the baseline 1.29. The RMS does not fall steadily.
- Table 2: every rule holds 8 state arrays: 5.55 MB on Cora, 2.32 GB projected at n = 1,134,890 x 64. `forcedirected` holds none.

## What it does not show

- No general claim. One graph (Cora), 64 dims, 3 seeds.
- No AUC claim. Random embeddings score AUC 0.53, not 0.50, and all AUC values here are above 0.99. AUC gaps under about 0.03 are not readable.
- `rho` has no recorded noise floor. The seed std (about 0.01 to 0.04) is the only noise estimate. Three seeds give a weak std.
- No memory claim from RSS. Process RSS (about 500 to 580 MB) is dominated by the libraries. The 2.32 GB is an arithmetic projection, not a measured run.
- No equal-quality time claim. `forcedirected` uses `random_drop_rate` 0.5 and the others 0, so the forces differ. The target RMS is a residual, not a quality level.
- `lbfgs_m` on `nbr_walk` is a control. Its numbers do not test the rule. Epoch-time ratios carry large std (for example 1.75 ± 0.26) and no controlled timing.
