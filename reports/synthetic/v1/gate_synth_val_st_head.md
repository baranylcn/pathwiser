# Gate for synthetic training data: `st_head` vs `st_head__synth25`, `st_head__synth50`, `st_head__synth100`

Fixed before any synthetic training data was generated. The largest candidate passes the gate only if all of the following hold.

- synthetic_gain: Top-1 on the synthetic validation set is above the reference (point estimate); the interval is reported
- learning_curve: Top-1 on the synthetic validation set never falls by more than 0.005 from one candidate to the next larger one
- benchmark_not_worse: benchmark validation Top-1 >= reference - 0.005
- unseen_service_not_worse: benchmark validation unseen-service Top-1 >= reference - 0.01
- not_read: benchmark test split and the realistic-v1 / realistic-v2 sets

## Benchmark validation (nothing may get worse)

| | Top-1 | MRR | unseen-service Top-1 | unseen-condition Top-1 |
|---|---:|---:|---:|---:|
| `st_head` | 0.876 | 0.932 | 0.877 | 0.896 |
| `st_head__synth25` | 0.863 | 0.925 | 0.856 | 0.897 |
| `st_head__synth50` | 0.868 | 0.927 | 0.862 | 0.900 |
| `st_head__synth100` | 0.870 | 0.929 | 0.874 | 0.893 |

## Synthetic validation set `synth_val` (95% scenario-bootstrap intervals; threshold from benchmark validation)

| | Top-1 | Decision acc. | False routing | Top-1 difference to reference |
|---|---|---|---|---|
| `st_head` | 0.601 [0.512, 0.686] | 0.460 [0.394, 0.525] | 0.320 [0.251, 0.390] | reference |
| `st_head__synth25` | 0.608 [0.525, 0.691] | 0.480 [0.411, 0.547] | 0.290 [0.226, 0.356] | 0.006 [-0.038, 0.055] |
| `st_head__synth50` | 0.608 [0.534, 0.684] | 0.485 [0.421, 0.549] | 0.310 [0.242, 0.374] | 0.006 [-0.044, 0.058] |
| `st_head__synth100` | 0.620 [0.535, 0.701] | 0.490 [0.421, 0.561] | 0.285 [0.218, 0.358] | 0.019 [-0.031, 0.065] |

## Verdict

- synthetic_gain: **True**
- learning_curve: **True**
- benchmark_not_worse: **False**
- unseen_service_not_worse: **True**
- pass: **False**
