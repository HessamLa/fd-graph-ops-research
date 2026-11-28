# anderson-bench report

2026-11-28. Main result: `results/lr0.5/summary.md` (lr 0.5). Full tables, epochs 100/150/200 and per-seed `rho` are there. Script: `summarize.py`.

## Goal

Test if `anderson` and `lbfgs_m` solve `F(Z) = dZ = 0` faster, or with less memory, than the plain step.
Split the gain into a rule effect and a drop effect (`random_drop_rate` 0.5 against 0).

## Setup

- Main graph Cora (n = 2,708), 64 dims, pairs `walk` and `nbr_walk`, 200 epochs, lr 0.5, seeds 42/43/44. Citeseer and Pubmed: section "Three graphs".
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

## What the data shows (Cora)

Each verdict names what it was judged against. AUC/F1: recorded floor 1.5%. `rho`: no recorded floor, seed range only (0.03 `walk`, 0.07 `nbr_walk`).

- AUC and F1 (Tables 3, 4): all rule and drop effects are under 0.011, inside the 1.5% floor. TIE.
- `walk`, `rho` (Table 4): the rule effect is -0.014 at epoch 200 (-0.024 at epoch 100), same sign in 3 of 3 seeds, but inside the seed range 0.03. TIE. A lower force residual (0.009 against 0.761) gives no higher `rho`.
- `nbr_walk`, `rho` (Table 4): the rule effect is +0.27 to +0.28 at epoch 200, in 3 of 3 seeds, against a seed range of 0.07 (no recorded floor). MEASUREMENT. Fixed budget of 200 epochs, lr 0.5; `plain_drop0` is not converged (RMS 0.76 `walk`, 1.09 `nbr_walk`) and the `anderson` gap shrinks by about 0.03 per 50 epochs (+0.314, +0.306, +0.274 at epochs 100/150/200). The effect at the fixed point is not measured. The drop effect is +0.09 (+0.083 to +0.104), just above the range 0.07. MEASUREMENT, weak.
- `nbr_walk`, `rho`: `anderson` 0.810, `sqn_old` and the control 0.817 (Table 3), inside the seed range 0.07. TIE, although `anderson` has the lowest force (0.360 against 1.29 and 1.59). Force order does not give `rho` order.
- Force (Table 4): drop 0 lowers the final RMS on `walk` (-1.31) and `nbr_walk` (-0.95). On `walk` the drop effect is larger than any rule effect (-0.72 to -0.75). Only `anderson` lowers the `nbr_walk` RMS further (-0.73); `sqn_old` and the control raise it. MEASUREMENT: every effect is far above its seed std (at most 0.33), but RMS has no recorded floor and is not a quality metric.
- Time to target (Table 1): `plain_drop0` reaches the `forcedirected` target at 100 epochs, not 200 (10-epoch grid, 3 of 3 seeds); read as an effective-step-size effect (INFERRED, see "Three graphs"). That is 59-63% of `anderson`'s gain in epochs and 70% in seconds. MEASUREMENT. Against `plain_drop0`, `anderson` needs 40 epochs, 0.51 s (`walk`) and 53 epochs, 1.13 s (`nbr_walk`), against 1.37 s and 3.01 s. MEASUREMENT (seed std at most 0.19 s).
- Cost (Table 1): rules take 1.4x to 2.0x `ms/epoch` of `plain_drop0`. HYPOTHESIS: this mostly measures Python dispatch of un-jitted rule ops on Cora (no profile was run). Do not extrapolate it to 1.13M nodes.
- Memory (Table 2): 8 arrays, 2.32 GB at n = 1,134,890 x 64 (float32, no temporaries). MEASUREMENT: the array count is exact. Only this number carries over. RSS does not separate the rules.

## Three graphs

Same protocol on Cora (n = 2,708), Citeseer (3,279; Planetoid copy, isolated nodes dropped) and Pubmed (19,717; Planetoid copy). 3 seeds, lr 0.5, epoch 200. Effects are paired means. Rule = `anderson` - `plain_drop0`. Drop = `plain_drop0` - `forcedirected`. Verdicts: `rho` against the per-graph seed range in brackets (no recorded floor; the unpaired range of the larger arm), AUC against the 1.5% floor. The paired per-seed sign is given in the bullets. A paired effect is not called TIE on the unpaired range alone. Per-graph tables: `results/{lr0.5,citeseer/lr0.5,pubmed/lr0.5}/summary.md`.

`walk`

| graph | rule rho | drop rho | rule AUC | drop AUC | rule RMS | drop RMS | `anderson` epochs, s to `forcedirected` target | ms/epoch ratio `anderson`/`forcedirected` |
|---|---|---|---|---|---|---|---|---|
| cora | -0.014 TIE (range 0.022) | -0.009 TIE (0.031) | -0.0011 TIE | -0.0006 TIE | -0.75 MEASUREMENT | -1.31 MEASUREMENT | 30, 0.39 | 1.82 ± 0.23 |
| citeseer | -0.037 MEASUREMENT (0.012) | +0.047 MEASUREMENT (0.012) | -0.0011 TIE | +0.0007 TIE | -1.00 MEASUREMENT | -1.35 MEASUREMENT | 30, 0.43 | 2.20 ± 0.51 |
| pubmed | -0.017 TIE (0.030) | -0.044 MEASUREMENT (0.030) | -0.0003 TIE | -0.0007 TIE | -0.85 MEASUREMENT | -1.97 MEASUREMENT | 50, 3.07 | 1.34 ± 0.13 (one seed 0.95) |

`nbr_walk` (`lbfgs_m` here is a control and is not used in this table)

| graph | rule rho | drop rho | rule AUC | drop AUC | rule RMS | drop RMS | `anderson` epochs, s to `forcedirected` target | ms/epoch ratio `anderson`/`forcedirected` |
|---|---|---|---|---|---|---|---|---|
| cora | +0.274 MEASUREMENT (0.065) | +0.090 MEASUREMENT (0.066) | +0.0006 TIE | +0.0005 TIE | -0.73 MEASUREMENT | -0.95 MEASUREMENT | 40, 0.85 | 1.41 ± 0.20 |
| citeseer | +0.332 MEASUREMENT (0.113) | +0.096 inside arm range 0.113, 9 of 9 paired seeds positive: TIE by range, see bullets | +0.0020 TIE | +0.0005 TIE | -0.50 MEASUREMENT | -0.72 MEASUREMENT | 30, 0.45 | 1.31 ± 0.08 |
| pubmed | +0.099 MEASUREMENT (0.053) | +0.065 MEASUREMENT (0.053) | -0.0002 TIE | 0.0000 TIE | -0.69 MEASUREMENT | -1.37 MEASUREMENT | 40, 6.33 | 1.08 ± 0.11 (one seed 0.95) |

RMS has no recorded floor; every RMS effect is far above its seed std (at most 0.05), so MEASUREMENT. `anderson` epochs: 30 to 50 on a grid of 10 (per-seed values: summary files). CLAIM is not allowed from any cell.

- Same on all three graphs: AUC and F1 effects are inside the 1.5% floor (largest: F1 +0.0086, Citeseer `nbr_walk` rule). TIE.
- Same on all three graphs: `anderson` and drop 0 both lower the final force RMS (effects far above the seed std). MEASUREMENT.
- `nbr_walk` rule effect: on Cora, Citeseer and Pubmed (64d, lr 0.5, 3 seeds), `anderson` on `nbr_walk` ends with a higher `rho` than `plain_drop0` at epoch 200 in 9 of 9 seed pairs (+0.27, +0.33, +0.10). Same sign in 9 of 9 seed pairs; MEASUREMENT: `rho` has no recorded floor, and `plain_drop0` is not converged. From epoch 150 to 200 `plain_drop0` `nbr_walk` `rho` still rises (+0.042, +0.043, +0.028) and the gap shrinks on Cora and Pubmed (Pubmed 0.135, 0.122, 0.099 at epochs 100/150/200). The size varies 3x.
- `nbr_walk` drop effect on `rho`: +0.09, +0.10, +0.07. Citeseer +0.096 is positive in 9 of 9 paired seeds (paired spread, std 0.0095) but inside the unpaired arm range 0.113. Both are shown. Same sign in 9 of 9 seed pairs on Cora and Pubmed also; MEASUREMENT on Cora and Pubmed, undecided on Citeseer.
- `walk` rule effect on `rho`: negative on all three graphs (-0.014, -0.037, -0.017), outside the arm range only on Citeseer. No graph shows a `rho` gain.
- Sign flip: the `walk` drop effect on `rho` is -0.009 (Cora, TIE), +0.047 (Citeseer), -0.044 (Pubmed). Likely cause (INFERRED): `forcedirected` `rho` still moves with the budget (Citeseer 0.722 to 0.828 from epoch 100 to 200), so the sign depends on the epoch budget.
- Time to target: `anderson` needs 30 to 50 epochs against 200 on every graph and pair. MEASUREMENT against the `forcedirected` RMS. `plain_drop0` needs exactly 100 in 18 of 18 runs. INFERRED reading: an effective-step-size effect, not a convergence gain. Drop 0.5 zeroes about half of the rows each epoch with no rescale, so the mean step per epoch is about half. The project ranks only at equal effective lr.
- `ms/epoch`: Pubmed (n = 19,717) gives a first reading at larger n. `forcedirected` takes 45.8 ms (`walk`) and 147.9 ms (`nbr_walk`). The ratio `anderson`/`forcedirected` (baseline: `forcedirected` in this table; Table 1 uses `plain_drop0`) is lower there (1.34, 1.08) than on Cora (1.82, 1.41), and higher on Citeseer `walk` (2.20). One Pubmed seed reads 0.95 (`anderson` faster than the plain step), so timing noise is large. Data only; no trend in 3 points; the cause stays a HYPOTHESIS (no profile was run).

## What the data does not show

- No general claim: three graphs, 3 seeds. Citeseer and Pubmed are Planetoid copies (the LINQS host is blocked), not the originals.
- Graph classes differ. On Citeseer only 9,010 of 20,000 `rho` pairs are scored (390 components; most dropped pairs have no path). Its average degree 2.78 puts it in class S by the project rule (`metrology.md:87`), where global `rho` is not the primary score. Cora (3.90) and Pubmed (4.50) are class H. Cora plus Pubmed meet rule L3 (one T1 and one T2 graph). A comparative claim still needs a true class S graph (tree or planar, e.g. wordnet, per-shell `rho`).
- No `rho` noise floor is recorded. The seed range is the only noise estimate.
- No wall-time curve of `rho` against time. `rho` is read at 4 epochs only.
- No test of `lbfgs_m` on `nbr_walk`: it is a control, and its precondition fails.
- No CLAIM on speed at 1.13M nodes (Pubmed is n = 19,717), and none on the cause of the `ms/epoch` ratio.
- No CLAIM that a lower force residual gives a better embedding. AUC/F1 tie, `walk` `rho` is not higher, and `nbr_walk` `rho` does not follow the residual order.

## What changed between lr 1.0 and lr 0.5

- AUC/F1 and `walk` `rho`: TIE at both lr. `nbr_walk` rules reach `rho` 0.81 to 0.82 at both lr.
- `forcedirected` ends with a higher force at lr 0.5 (2.07 `walk`, 2.04 `nbr_walk`) than at lr 1.0 (0.93, 1.29), and its `nbr_walk` `rho` is 0.447 against 0.539. The `nbr_walk` gap of `anderson` over `forcedirected` is +0.27 at lr 1.0 and +0.36 at lr 0.5. The lr 1.0 run had no `plain_drop0`, so it could not split rule and drop effect.
- Time-to-target is not comparable across lr: the target moved (`forcedirected` RMS 0.93 against 2.07), so a shorter time is not a rule speed-up.

## Use today

Anderson mixing is no WIN. It is a MEASUREMENT of faster convergence: it reaches the `forcedirected` force level in 30-50 epochs against 200, at 1.1x-2.2x the `ms/epoch` and 8 state arrays (2.32 GB at n = 1.13M, float32, no temporaries). On `nbr_walk` at 200 epochs it gives a higher `rho` than `plain_drop0` in 9 of 9 seed pairs (+0.10 to +0.33), while `plain_drop0` is still converging and `rho` has no recorded floor. On `walk`, and on AUC/F1 for both policies, it is a TIE or a small `rho` loss. It is a speed option, not a quality gain, until a `rho` floor, a class S graph and a converged `plain_drop0` run exist.

Not allowed: any `rho` win on `walk`, the `walk` drop effect on `rho` (sign flips), the cause of the `ms/epoch` ratio, any cross-lr comparison.

Next steps, cheapest first:
- (a) Bootstrap a `rho` floor on the existing Cora and Pubmed checkpoints. No training.
- (b) Run `plain_drop0` on Cora `nbr_walk` until its RMS reaches the 200-epoch `anderson` value.
- (c) Add wordnet with per-shell `rho`.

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
