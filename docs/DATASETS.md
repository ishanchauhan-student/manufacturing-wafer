# Dataset cards

## SECOM

| Field | Value |
| --- | --- |
| Publisher | UCI Machine Learning Repository |
| Creators | Michael McCann and Adrian Johnston |
| DOI | https://doi.org/10.24432/C54305 |
| Raw data | 1,567 rows × 590 numeric sensor measurements |
| Target | Original `-1 = pass`, `+1 = fail`; application `0 = pass`, `1 = fail` |
| Metadata | Timestamps in the separate label file |
| Missing values | Present, represented by `NaN` in the raw file |
| Feature names | Anonymized, zero-indexed sensor IDs |
| License | CC BY 4.0, with attribution |
| Source | https://archive.ics.uci.edu/dataset/179/secom |

UCI's metadata summary lists 591 attributes. WaferIQ validates the actual `secom.data` matrix, which has 590 sensor columns. Targets and timestamps are read separately. The raw dataset has 104 failures, making simple accuracy an inadequate primary metric. A reduced training sample, if used in a demonstration, is explicitly identified by the report.

The downloader writes a source receipt with acquisition time, URLs, and SHA-256 hashes. The modeling report records the actual loaded rows and columns. No sensor name is assigned a physical meaning without external documentation.

## WM-811K

| Field | Value |
| --- | --- |
| Original work | Wu, Jang, and Chen, wafer map failure pattern recognition |
| Publication DOI | https://doi.org/10.1109/TSM.2014.2364237 |
| Public distribution | https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map |
| Data | Die-status maps with variable dimensions and lot metadata |
| Encoding | `0 = outside`, `1 = passing die`, `2 = failing die` |
| Supervised target | Nine categories including the explicitly labeled `none` category |
| Unlabeled maps | Excluded from supervised training; not assumed healthy |
| Initial format | Legacy pandas pickle, converted locally to numeric NPZ |
| Dataset terms | Refer to the distribution and original work; retain their attribution |

The nine canonical labels are `none`, `Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Random`, `Scratch`, and `Near-full`. Normalized label spelling is internal; it does not create a new defect taxonomy.

Dataset acquisition, preparation, and training sizes are distinct. The full archive can be downloaded while a smaller labeled subset is used for a CPU experiment. WaferIQ stores the retained sample count and experiment mode; the project report must use those values. Converting a legacy pickle can require considerably more RAM than its compressed download size even when a later training cap is applied.

## Synthetic demonstration datasets

The synthetic sensor generator produces reproducible measurements and failure labels. The synthetic wafer generator produces categorical maps resembling the nine pattern classes. They are useful for software tests, offline demonstrations, and verifying that training and inference run end to end.

They are not a reconstruction of either public dataset. Their metrics measure performance on the generator's distribution and cannot be used to claim semiconductor manufacturing accuracy. `dataset.mode = synthetic` remains attached to every generated report and prediction artifact.
