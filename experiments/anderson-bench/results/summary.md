# anderson-bench summary

Dir `results`. Cora, lr ['1.0 (not recorded)'], seeds [42, 43, 44], 64 dims, 200 epochs. Values: mean ± std (n=3, ddof=1). `(all equal)` = std exactly 0.
This matrix has no `plain_drop0` run, so rule effect and drop effect cannot be separated.

## Table 1. Duration

`ms/epoch` excludes the first (compile) epoch. `total s` includes it. Ratio = per-seed `ms/epoch` over the baseline of the same seed. Target = 200-epoch force RMS of the baseline (same seed); RMS is logged on a grid of 10 epochs, so `epochs to target` is the first grid point at or below the target. Seconds to target = epoch x `ms/epoch`.

### pairs = walk

| method | ms/epoch | total s (200 ep) | ratio to forcedirected | ratio to plain_drop0 | epochs to fd target | s to fd target | epochs to plain_drop0 target | s to plain_drop0 target |
|---|---|---|---|---|---|---|---|---|
| forcedirected | 7.38 ± 0.06 | 2.69 ± 0.07 | 1.00 (all equal) | - | 200 (all equal) | 1.48 ± 0.01 | - | - |
| sqn_old | 11.07 ± 0.27 | 3.36 ± 0.13 | 1.50 ± 0.03 | - | 47 ± 6 | 0.52 ± 0.05 | - | - |
| lbfgs_m | 12.94 ± 1.98 | 3.65 ± 0.51 | 1.75 ± 0.26 | - | 50 (all equal) | 0.65 ± 0.10 | - | - |
| anderson | 11.43 ± 0.71 | 3.21 ± 0.11 | 1.55 ± 0.09 | - | 40 (all equal) | 0.46 ± 0.03 | - | - |

### pairs = nbr_walk

| method | ms/epoch | total s (200 ep) | ratio to forcedirected | ratio to plain_drop0 | epochs to fd target | s to fd target | epochs to plain_drop0 target | s to plain_drop0 target |
|---|---|---|---|---|---|---|---|---|
| forcedirected | 15.17 ± 1.84 | 4.27 ± 0.35 | 1.00 (all equal) | - | 200 (all equal) | 3.03 ± 0.37 | - | - |
| sqn_old | 19.38 ± 1.11 | 4.93 ± 0.27 | 1.30 ± 0.23 | - | 65 ± 7 (2/3 seeds) | 1.26 ± 0.24 (2/3 seeds) | - | - |
| lbfgs_m (CONTROL) | 20.58 ± 0.72 | 5.27 ± 0.12 | 1.37 ± 0.18 | - | not reached | not reached | - | - |
| anderson | 17.97 ± 0.25 | 4.59 ± 0.04 | 1.20 ± 0.15 | - | 40 (all equal) | 0.72 ± 0.01 | - | - |

## Table 2. Memory

Process RSS on Cora is dominated by the libraries. Its noise is about 10 times the rule state. It cannot separate the rules. Projection: float32, excludes temporaries.

### pairs = walk

| method | state arrays | state MB (Cora) | projected state GB (n=1,134,890 x 64) | peak RSS MB |
|---|---|---|---|---|
| forcedirected | 0 | 0.00 (all equal) | 0.000 (all equal) | 560 ± 4 |
| sqn_old | 8 | 5.55 (all equal) | 2.324 (all equal) | 560 ± 36 |
| lbfgs_m | 8 | 5.55 (all equal) | 2.324 (all equal) | 580 ± 5 |
| anderson | 8 | 5.55 (all equal) | 2.324 (all equal) | 564 ± 15 |

### pairs = nbr_walk

| method | state arrays | state MB (Cora) | projected state GB (n=1,134,890 x 64) | peak RSS MB |
|---|---|---|---|---|
| forcedirected | 0 | 0.00 (all equal) | 0.000 (all equal) | 499 ± 7 |
| sqn_old | 8 | 5.55 (all equal) | 2.324 (all equal) | 513 ± 4 |
| lbfgs_m (CONTROL) | 8 | 5.55 (all equal) | 2.324 (all equal) | 531 ± 3 |
| anderson | 8 | 5.55 (all equal) | 2.324 (all equal) | 555 ± 3 |

## Table 3. Quality

Diff = per-seed value minus `forcedirected` at the same epoch and seed. `rho` also lists the 3 seed values. Epoch 50 is not shown (no quality claim).

### pairs = walk

| method | epoch | AUC | AUC diff | F1 | F1 diff | rho | rho per seed | rho diff | final RMS force |
|---|---|---|---|---|---|---|---|---|---|
| forcedirected | 100 | 0.9951 ± 0.0008 | - | 0.9696 ± 0.0038 | - | 0.7885 ± 0.0144 | 0.7871, 0.7749, 0.8035 | - |  |
|  | 150 | 0.9949 ± 0.0013 | - | 0.9693 ± 0.0041 | - | 0.7813 ± 0.0125 | 0.7791, 0.7701, 0.7947 | - |  |
|  | 200 | 0.9943 ± 0.0018 | - | 0.9690 ± 0.0051 | - | 0.7784 ± 0.0112 | 0.7766, 0.7682, 0.7903 | - | 0.928 ± 0.020 |
| sqn_old | 100 | 0.9937 ± 0.0018 | -0.0014 ± 0.0011 | 0.9683 ± 0.0072 | -0.0012 ± 0.0034 | 0.7653 ± 0.0097 | 0.7653, 0.7556, 0.7750 | -0.0232 ± 0.0048 |  |
|  | 150 | 0.9934 ± 0.0025 | -0.0015 ± 0.0011 | 0.9666 ± 0.0076 | -0.0027 ± 0.0036 | 0.7650 ± 0.0102 | 0.7651, 0.7547, 0.7751 | -0.0163 ± 0.0029 |  |
|  | 200 | 0.9936 ± 0.0020 | -0.0007 ± 0.0005 | 0.9674 ± 0.0055 | -0.0016 ± 0.0006 | 0.7650 ± 0.0104 | 0.7649, 0.7546, 0.7754 | -0.0134 ± 0.0016 | 0.034 ± 0.011 |
| lbfgs_m | 100 | 0.9936 ± 0.0021 | -0.0015 ± 0.0014 | 0.9669 ± 0.0063 | -0.0026 ± 0.0026 | 0.7659 ± 0.0100 | 0.7660, 0.7558, 0.7759 | -0.0226 ± 0.0045 |  |
|  | 150 | 0.9934 ± 0.0024 | -0.0015 ± 0.0012 | 0.9680 ± 0.0068 | -0.0013 ± 0.0027 | 0.7651 ± 0.0104 | 0.7653, 0.7547, 0.7755 | -0.0162 ± 0.0028 |  |
|  | 200 | 0.9932 ± 0.0019 | -0.0011 ± 0.0011 | 0.9683 ± 0.0072 | -0.0007 ± 0.0021 | 0.7650 ± 0.0102 | 0.7652, 0.7547, 0.7751 | -0.0134 ± 0.0019 | 0.036 ± 0.008 |
| anderson | 100 | 0.9936 ± 0.0025 | -0.0015 ± 0.0018 | 0.9668 ± 0.0057 | -0.0028 ± 0.0019 | 0.7662 ± 0.0101 | 0.7664, 0.7560, 0.7762 | -0.0223 ± 0.0045 |  |
|  | 150 | 0.9937 ± 0.0025 | -0.0012 ± 0.0011 | 0.9676 ± 0.0074 | -0.0018 ± 0.0034 | 0.7651 ± 0.0104 | 0.7653, 0.7546, 0.7754 | -0.0162 ± 0.0029 |  |
|  | 200 | 0.9934 ± 0.0020 | -0.0009 ± 0.0002 | 0.9665 ± 0.0073 | -0.0025 ± 0.0023 | 0.7650 ± 0.0104 | 0.7651, 0.7546, 0.7753 | -0.0134 ± 0.0018 | 0.011 ± 0.000 |

### pairs = nbr_walk

| method | epoch | AUC | AUC diff | F1 | F1 diff | rho | rho per seed | rho diff | final RMS force |
|---|---|---|---|---|---|---|---|---|---|
| forcedirected | 100 | 0.9959 ± 0.0016 | - | 0.9708 ± 0.0059 | - | 0.4480 ± 0.0349 | 0.4875, 0.4214, 0.4350 | - |  |
|  | 150 | 0.9965 ± 0.0012 | - | 0.9737 ± 0.0063 | - | 0.4976 ± 0.0340 | 0.5335, 0.4659, 0.4933 | - |  |
|  | 200 | 0.9964 ± 0.0013 | - | 0.9746 ± 0.0046 | - | 0.5392 ± 0.0335 | 0.5728, 0.5059, 0.5387 | - | 1.293 ± 0.026 |
| sqn_old | 100 | 0.9962 ± 0.0013 | 0.0003 ± 0.0008 | 0.9759 ± 0.0056 | 0.0050 ± 0.0012 | 0.8212 ± 0.0066 | 0.8281, 0.8204, 0.8150 | 0.3732 ± 0.0298 |  |
|  | 150 | 0.9963 ± 0.0010 | -0.0002 ± 0.0011 | 0.9709 ± 0.0068 | -0.0028 ± 0.0021 | 0.8184 ± 0.0019 | 0.8165, 0.8183, 0.8204 | 0.3208 ± 0.0351 |  |
|  | 200 | 0.9964 ± 0.0012 | 0.0000 ± 0.0009 | 0.9747 ± 0.0039 | 0.0001 ± 0.0014 | 0.8164 ± 0.0043 | 0.8168, 0.8205, 0.8118 | 0.2772 ± 0.0355 | 2.621 ± 0.984 |
| lbfgs_m (CONTROL) | 100 | 0.9968 ± 0.0009 | 0.0008 ± 0.0019 | 0.9767 ± 0.0031 | 0.0058 ± 0.0039 | 0.8215 ± 0.0053 | 0.8236, 0.8155, 0.8253 | 0.3735 ± 0.0325 |  |
|  | 150 | 0.9960 ± 0.0009 | -0.0005 ± 0.0018 | 0.9716 ± 0.0079 | -0.0021 ± 0.0041 | 0.8175 ± 0.0040 | 0.8168, 0.8218, 0.8138 | 0.3199 ± 0.0363 |  |
|  | 200 | 0.9939 ± 0.0021 | -0.0025 ± 0.0009 | 0.9696 ± 0.0069 | -0.0050 ± 0.0023 | 0.8159 ± 0.0057 | 0.8144, 0.8222, 0.8110 | 0.2767 ± 0.0376 | 3.324 ± 1.535 |
| anderson | 100 | 0.9971 ± 0.0013 | 0.0012 ± 0.0005 | 0.9768 ± 0.0049 | 0.0059 ± 0.0019 | 0.7778 ± 0.0090 | 0.7812, 0.7846, 0.7676 | 0.3298 ± 0.0349 |  |
|  | 150 | 0.9970 ± 0.0013 | 0.0005 ± 0.0010 | 0.9773 ± 0.0059 | 0.0036 ± 0.0040 | 0.8039 ± 0.0074 | 0.8062, 0.8098, 0.7956 | 0.3063 ± 0.0358 |  |
|  | 200 | 0.9970 ± 0.0009 | 0.0007 ± 0.0004 | 0.9766 ± 0.0042 | 0.0021 ± 0.0025 | 0.8116 ± 0.0059 | 0.8135, 0.8163, 0.8049 | 0.2724 ± 0.0353 | 0.358 ± 0.022 |

