# CCSR · Classification with Noisy Few-Shot Support Labels

**[学生交接说明 · 全文重写、逐图重画和实验复核](HANDOFF.md)**

## Reproduce the figures

[绘图代码、数据和中文说明](figures/README.md) · [Plotting inputs and Python scripts](figures/)

Use a separate Python environment for the plotting dependencies. From the repository root, run

~~~bash
python -m pip install -r figures/requirements.txt
python figures/reproduce.py --out plots
~~~

For the original photographs, see the local input options in the figure guide. The default offline example uses editable diagrams in their place.


This repository supplies the CCSR learner used for the ICME 2027 manuscript and a feature-level EuroSAT example. It runs the classifier from the frozen support features, observed noisy support labels, class text features and unlabeled query features. Query labels are stored separately and enter the scorer after all predictions have been written.

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

## Check the split experiment in Table 4

Run [`python check_splits.py`](check_splits.py) from the repository root. The script needs only Python's standard library. It uses [140 rows of grouped correct counts and denominators](checks/split_counts.csv) for seven methods, five datasets, two flip rules and two noise rates. It recomputes the Even, Skew, Rare and Common columns. Orig. uses the original tasks and is outside this check. No model is refit.

Each draw divides the same 16 supports per class into two complementary halves. Even gives each class 8 supports per half. Skew gives half of the classes 2 and the other half 14, with roles reversed in the second half. An unpaired class keeps 8 in both halves. It contributes to Skew and is excluded from Rare and Common. Each class has 100 queries, reused across tasks. Counts include repeated decisions.

Compute each percentage within its own row. Equal denominators within a setting make this equivalent to averaging halves and draws. Then average the four settings per dataset and give all five datasets equal weight. Pooling all query counts across datasets would give larger tasks more weight. Use unrounded values for contrasts.

Under skew, CCSR gains 0.60 percentage points in balanced accuracy over Equal but loses 6.62 points in rare-class recall. Against Margins, CCSR gains 0.22 and 0.64 points, respectively. The two directions for rare-class recall both hold in all 20 dataset and noise settings. These are descriptive comparisons on shared queries.

## Configuration

The tuple `(lambda, tau, gamma, beta) = (10, 0.5, 32, 4)` was selected on the development datasets. These settings are frozen across all EuroSAT evaluation splits. The solver stops when the stationarity residual is at most 1e-8. The kernel uses the fixed exponent coefficient 1.75 and the ridge factor encoded in `ccsr.py`. Start with this tuple for the same feature scaling and support protocol. Use separate development tasks to retune those four coefficients for a different setup.

## Example and expected results

The example contains twenty original EuroSAT draws. Each draw covers uniform and text-neighbor labeling errors, two noise levels and 4, 8 and 16 examples per class. This gives 240 fitted configurations and the four EuroSAT cells in Table 1. Evaluation averages per-class accuracies, then averages the 60 results in each cell.

| Noise type | 20% | 40% |
|---|---:|---:|
| Uniform flips | 81.44 | 76.41 |
| Text-neighbor flips | 80.56 | 74.14 |

The learner is byte-identical to the sealed AutoDL experiment. Every distributed feature, support index, observed label and query index was checked against the input packets for those original fits. The expected scores come from the verified AutoDL records. The standalone entry point was added for this release. A fresh anonymous clone was verified end to end on Windows x64 with Python 3.13.9, NumPy 2.5.0 and SciPy 1.18.0. A CPU run refitted all 240 cases, matched the per-case archived scores and reproduced all four Table 1 entries.

## Data attribution

EuroSAT by Patrick Helber, Benjamin Bischke, Andreas Dengel and Damian Borth, [official repository](https://github.com/phelber/EuroSAT) and [dataset paper](https://arxiv.org/abs/1709.00029). The example contains precomputed visual and text features and the frozen weak-label protocol. Original Sentinel imagery and model weights are not distributed. The visual features derive from modified Copernicus Sentinel data. The original EuroSAT license notice is retained alongside the example.
