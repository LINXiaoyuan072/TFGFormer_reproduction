# Hardanger one-day course reproduction results

All values below are mean ± sample SD over three independent seeds.
Main/paper comparison uses official-style batch-mean global metrics; diagnostic tables also retain missing-only metrics.

| Model | Missing | RE | MAE (g) | RMSE (g) |
|---|---:|---:|---:|---:|
| TFGFormer (MSDF) | 25% | 0.018365 ± 0.000822 | 0.000118487 ± 7.8e-06 | 0.000367422 ± 1.6e-05 |
| TFGFormer (MSDF) | 50% | 0.031394 ± 0.001034 | 0.000295323 ± 1.5e-05 | 0.000627805 ± 2.1e-05 |
| TFGFormer (MSDF) | 75% | 0.051289 ± 0.002208 | 0.00057806 ± 3.7e-05 | 0.00102536 ± 4.4e-05 |
| DilateFormer | 25% | 0.022806 ± 0.002152 | 0.000149153 ± 1.3e-05 | 0.000456146 ± 4.3e-05 |
| DilateFormer | 50% | 0.037044 ± 0.002429 | 0.000351805 ± 2.3e-05 | 0.00074059 ± 4.8e-05 |
| DilateFormer | 75% | 0.075741 ± 0.021147 | 0.000877436 ± 0.00025 | 0.00151276 ± 0.00042 |
| Standard MHA | 75% | 0.058301 ± 0.001320 | 0.00065987 ± 2.6e-05 | 0.00116533 ± 2.6e-05 |
| No Transformer | 75% | 0.058099 ± 0.000337 | 0.000640751 ± 1.3e-05 | 0.00116134 ± 6.6e-06 |

## Figure index

- V1: S75 validation-loss convergence.
- V2: TFGFormer vs DilateFormer at 25/50/75% missing, with paper TFGFormer means.
- V3/V4: representative S75 sample 598, missing sensor 05.
- V5: prediction vs measurement over all S75 missing-channel values (seed 0).
- V6: full MSDF vs standard MHA vs no-Transformer ablation.
- V7: normalized 0–4 Hz amplitude-spectrum error.
- V8: effective wall time per executed epoch.
- V9: S75 accuracy–time Pareto comparison.
- V10: sensor-wise Transformer ablation gains.
- V11: six-case S75 time-domain reconstruction gallery (PNG/PDF).
- V12: matching six-case S75 spectrum reconstruction gallery (PNG/PDF).
- V13: six-case × four-model S75 waveform matrix. Each panel compares measured data with only one reconstruction; axes are shared within each case row.
- V14: matching six-case × four-model S75 spectrum matrix over 0–5 Hz, with one model per panel.
- V15: one-day course experiment configuration and hyperparameter comparison against the paper (PNG/PDF/CSV).
- V16: one-row-per-run table for all 24 completed trainings, including best epoch, test metrics, elapsed time, and status (PNG/PDF/CSV).

The four-model matrices use seed 0 and S75 because Standard MHA and No Transformer were trained as S75 ablations. Exact per-panel RMSE, MAE, and 0–4 Hz spectrum errors are in `four_model_gallery_metrics.csv`.

Representative trace selection was deterministic: median TFGFormer sample RMSE; median missing-sensor RMSE within that sample.
