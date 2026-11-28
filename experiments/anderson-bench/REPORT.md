# anderson-bench report

2026-11-28. Main result: `results/lr0.5/summary.md` (lr 0.5). Full tables, epochs 100/150/200 and per-seed `rho` are there. Script: `summarize.py`.

## Goal

Test if `anderson` and `lbfgs_m` solve `F(Z) = dZ = 0` faster, or with less memory, than the plain step.
Split the gain into a rule effect and a drop effect (`random_drop_rate` 0.5 against 0).

## Setup

- Cora (n = 2,708), 64 dims, pairs `walk` and `nbr_walk`, 200 epochs, lr 0.5, seeds 42/43/44. ONE graph.
- `forcedirected`: plain step, drop 0.5 (production). `plain_drop0`: plain step, drop 0. `sqn_old`, `lbfgs_m`, `anderson`: drop 0. `lbfgs_m` on `nbr_walk` is a CONTROL (its precondition fails).
- Link prediction: protocol `fodiwalk_dist` (AUC, F1). `rho`: Spearman, Euclidean Z distance against BFS hops, `metrology_h` settings (200 sources, 20,000 pairs asked, min hop 2, 16,720 pairs scored).
- Effective lr is undefined for `anderson` and `lbfgs_m` (lr is a mixing factor or step scale there). The plain arms run at lr 0.5.
- Effect = paired per-seed difference. Rule effect = rule - `plain_drop0`. Drop effect = `plain_drop0` - `forcedirected`. Values: mean ± std over 3 seeds.
- Verdict words: TIE (inside the recorded floor or the seed range), MEASUREMENT (outside the noise, no recorded floor for the metric), CLAIM (not allowed from this data). AUC and F1 have a recorded 1.5% floor. `rho` has none; its seed range (max - min of 3 seeds) is 0.03 (`walk`) and 0.07 (`nbr_walk`).

## Results (epoch 200 unless noted)

Table 1. Duration. `ms/epoch` excludes the compile epoch. Target = 200-epoch force RMS of the baseline, same seed, on a grid of 10 epochs. Time = epoch x `ms/epoch`.

| pairs | method | ms/epoch | ratio to plain_drop0 | epochs, s to `forcedirected` target | epochs, s to `plain_drop0` target |
|---|---|---|---|---|---|
| walk | forcedirected | 7.07 ± 0.23 | 1.03 ± 0.02 | 200, 1.41 | not reached |
| walk | plain_drop0 | 6.85 ± 0.36 | 1.00 | 100, 0.69 ± 0.04 | 200, 1.37 ± 0.07 |
| walk | sqn_old | 10.39 ± 1.63 | 1.51 ± 0.16 | 30, 0.31 ± 0.05 | 50, 0.52 ± 0.08 |
| walk | lbfgs_m | 13.63 ± 1.87 | 2.00 ± 0.33 | 30, 0.41 ± 0.06 | 53 ± 6, 0.73 ± 0.15 |
| walk | anderson | 12.83 ± 1.22 | 1.88 ± 0.27 | 30, 0.38 ± 0.04 | 40, 0.51 ± 0.05 |
| nbr_walk | forcedirected | 15.14 ± 1.28 | 1.01 ± 0.08 | 200, 3.03 ± 0.26 | not reached |
| nbr_walk | plain_drop0 | 15.07 ± 0.35 | 1.00 | 100, 1.51 ± 0.03 | 200, 3.01 ± 0.07 |
| nbr_walk | sqn_old | 22.08 ± 0.46 | 1.47 ± 0.05 | 43 ± 6, 0.96 ± 0.13 | 77 ± 6, 1.69 ± 0.10 |
| nbr_walk | lbfgs_m (CONTROL) | 22.01 ± 0.90 | 1.46 ± 0.03 | 57 ± 6, 1.24 ± 0.10 | not reached |
| nbr_walk | anderson | 21.16 ± 1.28 | 1.41 ± 0.11 | 40, 0.85 ± 0.05 | 53 ± 6, 1.13 ± 0.19 |

(A bare epoch has std 0 over 3 seeds. `plain_drop0` reaches its own target at epoch 200 by definition.)

Table 2. Memory. Every rule: 8 state arrays, 5.55 MB on Cora, 2.324 GB projected at n = 1,134,890 x 64 (float32, no temporaries). `forcedirected` and `plain_drop0`: 0. Peak RSS is 481 to 575 MB with no order tied to the rules: the library noise is about 10 times the state size.

Table 3. Quality at epoch 200. Final RMS = full-force RMS at epoch 200.

| pairs | method | AUC | F1 | rho (per seed) | final RMS |
|---|---|---|---|---|---|
| walk | forcedirected | 0.9951 ± 0.0009 | 0.9699 ± 0.0043 | 0.7873 ± 0.0158 (.784 .773 .805) | 2.073 ± 0.033 |
| walk | plain_drop0 | 0.9944 ± 0.0017 | 0.9688 ± 0.0086 | 0.7787 ± 0.0111 (.777 .769 .791) | 0.761 ± 0.007 |
| walk | sqn_old | 0.9934 ± 0.0020 | 0.9680 ± 0.0080 | 0.7649 ± 0.0105 (.765 .754 .775) | 0.027 ± 0.007 |
| walk | lbfgs_m | 0.9935 ± 0.0018 | 0.9667 ± 0.0087 | 0.7650 ± 0.0103 (.765 .755 .775) | 0.046 ± 0.037 |
| walk | anderson | 0.9933 ± 0.0018 | 0.9675 ± 0.0087 | 0.7650 ± 0.0103 (.765 .755 .775) | 0.009 ± 0.000 |
| nbr_walk | forcedirected | 0.9961 ± 0.0019 | 0.9737 ± 0.0020 | 0.4468 ± 0.0337 (.483 .417 .440) | 2.044 ± 0.019 |
| nbr_walk | plain_drop0 | 0.9966 ± 0.0010 | 0.9769 ± 0.0048 | 0.5369 ± 0.0330 (.566 .501 .544) | 1.093 ± 0.024 |
| nbr_walk | sqn_old | 0.9963 ± 0.0011 | 0.9751 ± 0.0044 | 0.8169 ± 0.0056 (.822 .818 .811) | 1.289 ± 0.195 |
| nbr_walk | lbfgs_m (CONTROL) | 0.9961 ± 0.0022 | 0.9745 ± 0.0056 | 0.8173 ± 0.0047 (.820 .820 .812) | 1.593 ± 0.313 |
| nbr_walk | anderson | 0.9972 ± 0.0010 | 0.9768 ± 0.0048 | 0.8104 ± 0.0058 (.813 .815 .804) | 0.360 ± 0.022 |

Table 4. Drop effect and rule effect (paired, mean ± std).

| pairs | effect | rho@100 | rho@150 | rho@200 | AUC@200 | final RMS |
|---|---|---|---|---|---|---|
| walk | drop | 0.000 ± 0.001 | -0.013 ± 0.004 | -0.009 ± 0.005 | -0.0006 ± 0.0011 | -1.312 ± 0.030 |
| walk | anderson | -0.023 ± 0.003 | -0.016 ± 0.003 | -0.014 ± 0.002 | -0.0011 ± 0.0002 | -0.752 ± 0.007 |
| walk | lbfgs_m | -0.024 ± 0.004 | -0.017 ± 0.003 | -0.014 ± 0.002 | -0.0010 ± 0.0002 | -0.715 ± 0.044 |
| walk | sqn_old | -0.024 ± 0.005 | -0.017 ± 0.002 | -0.014 ± 0.002 | -0.0010 ± 0.0003 | -0.734 ± 0.014 |
| nbr_walk | drop | 0.063 ± 0.014 | 0.077 ± 0.014 | 0.090 ± 0.012 | 0.0005 ± 0.0009 | -0.951 ± 0.021 |
| nbr_walk | anderson | 0.314 ± 0.023 | 0.306 ± 0.035 | 0.274 ± 0.036 | 0.0006 ± 0.0003 | -0.733 ± 0.003 |
| nbr_walk | lbfgs_m (CONTROL) | 0.370 ± 0.036 | 0.325 ± 0.033 | 0.280 ± 0.034 | -0.0005 ± 0.0020 | 0.500 ± 0.328 |
| nbr_walk | sqn_old | 0.372 ± 0.037 | 0.326 ± 0.031 | 0.280 ± 0.032 | -0.0003 ± 0.0010 | 0.196 ± 0.179 |

## What the data shows

Each verdict names what it was judged against. AUC/F1: recorded floor 1.5%. `rho`: no recorded floor, seed range only (0.03 `walk`, 0.07 `nbr_walk`).

- AUC and F1 (Tables 3, 4): all rule and drop effects are under 0.011, inside the 1.5% floor. TIE.
- `walk`, `rho` (Table 4): the rule effect is -0.014 at epoch 200 (-0.024 at epoch 100), same sign in 3 of 3 seeds, but inside the seed range 0.03. TIE. A lower force residual (0.009 against 0.761) gives no higher `rho`.
- `nbr_walk`, `rho` (Table 4): the rule effect is +0.27 to +0.28 at epoch 200, in 3 of 3 seeds, against a seed range of 0.07 (no recorded floor). MEASUREMENT. Fixed budget of 200 epochs, lr 0.5; `plain_drop0` is not converged (RMS 0.76 `walk`, 1.09 `nbr_walk`) and the `anderson` gap shrinks by about 0.03 per 50 epochs (+0.314, +0.306, +0.274 at epochs 100/150/200). The effect at the fixed point is not measured. The drop effect is +0.09 (+0.083 to +0.104), just above the range 0.07. MEASUREMENT, weak.
- `nbr_walk`, `rho`: `anderson` 0.810, `sqn_old` and the control 0.817 (Table 3), inside the seed range 0.07. TIE, although `anderson` has the lowest force (0.360 against 1.29 and 1.59). Force order does not give `rho` order.
- Force (Table 4): drop 0 lowers the final RMS on `walk` (-1.31) and `nbr_walk` (-0.95). On `walk` the drop effect is larger than any rule effect (-0.72 to -0.75). Only `anderson` lowers the `nbr_walk` RMS further (-0.73); `sqn_old` and the control raise it. MEASUREMENT: every effect is far above its seed std (at most 0.33), but RMS has no recorded floor and is not a quality metric.
- Time to target (Table 1): drop 0 alone halves the epochs to the `forcedirected` target (200 to 100, 10-epoch grid, 3 of 3 seeds). That is 59-63% of `anderson`'s gain in epochs and 70% in seconds. MEASUREMENT. Against `plain_drop0`, `anderson` needs 40 epochs, 0.51 s (`walk`) and 53 epochs, 1.13 s (`nbr_walk`), against 1.37 s and 3.01 s. MEASUREMENT (seed std at most 0.19 s).
- Cost (Table 1): rules take 1.4x to 2.0x `ms/epoch` of `plain_drop0`. HYPOTHESIS: this mostly measures Python dispatch of un-jitted rule ops on Cora (no profile was run). Do not extrapolate it to 1.13M nodes.
- Memory (Table 2): 8 arrays, 2.32 GB at n = 1,134,890 x 64 (float32, no temporaries). MEASUREMENT: the array count is exact. Only this number carries over. RSS does not separate the rules.

## What the data does not show

- No general claim: ONE graph (Cora), 3 seeds. No second graph (pubmed is missing, project rule L3).
- No `rho` noise floor is recorded. The seed range is the only noise estimate.
- No wall-time curve of `rho` against time. `rho` is read at 4 epochs only.
- No test of `lbfgs_m` on `nbr_walk`: it is a control, and its precondition fails.
- No CLAIM on speed at 1.13M nodes, and none on the cause of the `ms/epoch` ratio.
- No CLAIM that a lower force residual gives a better embedding. AUC/F1 tie, `walk` `rho` is not higher, and `nbr_walk` `rho` does not follow the residual order.

## What changed between lr 1.0 and lr 0.5

- AUC/F1 and `walk` `rho`: TIE at both lr. `nbr_walk` rules reach `rho` 0.81 to 0.82 at both lr.
- `forcedirected` ends with a higher force at lr 0.5 (2.07 `walk`, 2.04 `nbr_walk`) than at lr 1.0 (0.93, 1.29), and its `nbr_walk` `rho` is 0.447 against 0.539. The `nbr_walk` gap of `anderson` over `forcedirected` is +0.27 at lr 1.0 and +0.36 at lr 0.5. The lr 1.0 run had no `plain_drop0`, so it could not split rule and drop effect.
- Time-to-target is not comparable across lr: the target moved (`forcedirected` RMS 0.93 against 2.07), so a shorter time is not a rule speed-up.

## Use today

Allowed in an email, tagged "Cora, 3 seeds, lr 0.5, MEASUREMENT":
- AUC/F1: TIE.
- `nbr_walk` rule effect on `rho`: +0.27 at 200 epochs, with the caveat above (not converged, gap shrinking).
- Drop 0 halves the epochs to the `forcedirected` target.
- Memory: 8 state arrays, 2.32 GB at n = 1.13M (float32, no temporaries).

Not allowed: any `rho` win, the cause of the `ms/epoch` ratio, any cross-lr comparison. For a paper: nothing comparative until one larger graph (pubmed, data missing) is added.

## Appendix: first run, lr 1.0, NOT rule-compliant

Kept only for the record. Project rules exclude lr 1.0. No `plain_drop0` run, so no effect split. Full tables: `results/summary.md`. Epoch 200, 3 seeds:

| pairs | method | AUC | rho | final RMS | epochs to `forcedirected` target |
|---|---|---|---|---|---|
| walk | forcedirected | 0.9943 ± 0.0018 | 0.7784 ± 0.0112 | 0.928 ± 0.020 | 200 |
| walk | anderson | 0.9934 ± 0.0020 | 0.7650 ± 0.0104 | 0.011 ± 0.000 | 40 |
| walk | lbfgs_m | 0.9932 ± 0.0019 | 0.7650 ± 0.0102 | 0.036 ± 0.008 | 50 |
| nbr_walk | forcedirected | 0.9964 ± 0.0013 | 0.5392 ± 0.0335 | 1.293 ± 0.026 | 200 |
| nbr_walk | anderson | 0.9970 ± 0.0009 | 0.8116 ± 0.0059 | 0.358 ± 0.022 | 40 |
| nbr_walk | lbfgs_m (CONTROL) | 0.9939 ± 0.0021 | 0.8159 ± 0.0057 | 3.324 ± 1.535 | not reached |
