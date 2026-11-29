# Gate for synthetic training data: `st_lgbm` vs `st_lgbm__synth25`, `st_lgbm__synth50`, `st_lgbm__synth100`

Fixed before any synthetic training data was generated. The largest candidate passes the gate only if all of the following hold.

- synthetic_gain: Top-1 on the synthetic validation set is above the reference (point estimate); the interval is reported
- learning_curve: Top-1 on the synthetic validation set never falls by more than 0.005 from one candidate to the next larger one
- benchmark_not_worse: benchmark validation Top-1 >= reference - 0.005
- unseen_service_not_worse: benchmark validation unseen-service Top-1 >= reference - 0.01
- not_read: benchmark test split and the realistic-v1 / realistic-v2 sets

## Benchmark validation (nothing may get worse)

| | Top-1 | MRR | unseen-service Top-1 | unseen-condition Top-1 |
|---|---:|---:|---:|---:|
| `st_lgbm` | 0.893 | 0.942 | 0.902 | 0.909 |
| `st_lgbm__synth25` | 0.889 | 0.940 | 0.892 | 0.908 |
| `st_lgbm__synth50` | 0.888 | 0.939 | 0.891 | 0.911 |
| `st_lgbm__synth100` | 0.888 | 0.939 | 0.893 | 0.909 |

## Synthetic validation set `synth_val` (95% scenario-bootstrap intervals; threshold from benchmark validation)

| | Top-1 | Decision acc. | False routing | Top-1 difference to reference |
|---|---|---|---|---|
| `st_lgbm` | 0.683 [0.608, 0.758] | 0.530 [0.463, 0.599] | 0.260 [0.191, 0.333] | reference |
| `st_lgbm__synth25` | 0.683 [0.614, 0.753] | 0.505 [0.445, 0.564] | 0.235 [0.174, 0.300] | 0.000 [-0.037, 0.033] |
| `st_lgbm__synth50` | 0.665 [0.586, 0.742] | 0.500 [0.430, 0.572] | 0.260 [0.195, 0.325] | -0.019 [-0.056, 0.019] |
| `st_lgbm__synth100` | 0.690 [0.622, 0.758] | 0.545 [0.480, 0.609] | 0.230 [0.168, 0.298] | 0.006 [-0.013, 0.026] |

## Verdict

- synthetic_gain: **True**
- learning_curve: **False**
- benchmark_not_worse: **False**
- unseen_service_not_worse: **True**
- pass: **False**
