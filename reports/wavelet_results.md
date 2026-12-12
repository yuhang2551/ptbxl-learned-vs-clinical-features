# Wavelet + NN baseline

db6 as in the official code, 3 seeds, fold 10 macro-AUC (runs/wavelet/db6). Paper values from the
official leaderboard, with the largest deviation of the published interval.

| Task | Paper | Ours, mean of seeds | Seeds | Inside paper's interval |
| --- | --- | --- | --- | --- |
| all | 0.849 ± 0.013 | 0.829651 | 0.827846, 0.830819, 0.830287 | no |
| diagnostic | 0.855 ± 0.015 | 0.844040 | 0.836265, 0.848353, 0.847501 | yes |
| subdiagnostic | 0.859 ± 0.016 | 0.857671 | 0.857599, 0.865826, 0.849589 | yes |
| superdiagnostic | 0.874 ± 0.007 | 0.871044 | 0.871035, 0.870800, 0.871296 | yes |
| form | 0.757 ± 0.029 | 0.754968 | 0.759534, 0.740273, 0.765096 | yes |
| rhythm | 0.890 ± 0.024 | 0.897505 | 0.894163, 0.900495, 0.897856 | yes |
