# Distribution-valued Causal Machine Learning

Simulation code for *Causal Policy Evaluation with Distribution-valued Outcomes under Continuous Interventions*.

## Requirements

Use Python 3.8 to 3.11 and run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

Training uses CUDA. Use `--device cpu` to train on the CPU.

## Repository structure

| File | Purpose |
| --- | --- |
| `replicate.py` | Command-line entry point and saved-model checks |
| `data.py` | Synthetic samples, treatment assignment, Gaussian-convolved oracle functions, and finite-grid reconstruction |
| `models.py` | NFR and CNF architectures, including the flow normalization layers |
| `training.py` | Functional regression, propensity estimators, and neural checkpoint selection |
| `estimation.py` | Cross-fitted estimation, policy evaluation, bandwidth selection, and simulation workflows |
| `report.py` | Tables, Monte Carlo summaries, paired intervals, and Figures 3, 7, and 8 |
| `reference/` | The latest 100-replication results, oracle inputs, sensitivity scores, and fixed cost grid |

## 1. Generate tables and figures from archived results

```bash
python replicate.py
```

This command reads the replication-level arrays in `reference/results.npz` and the two sensitivity CSVs, then returns **Tables 1-5** as CSV and LaTeX files, and **Figures 3, 7, and 8** as PNG and PDF files, in `outputs/paper/`. It only aggregates saved numerical results and draws figures; it does not load model checkpoints, rerun predictions, or train models. The archived results were calculated using the latest CNF validation checkpoints, without a second CNF refit. Those checkpoints are not included in this repository.

| Output | Experiment |
| --- | --- |
| Table 1 | Outcome regression MISE and propensity density RMSE |
| Table 2 | Dist-ATE MISE for the 25 nuisance combinations |
| Table 3 | Dist-DR, Dist-IPW, and Dist-DML under four nuisance specifications |
| Table 4 | Oracle finite-quantile reconstruction versus fitted Dist-DML |
| Table 5 | Statistical policy regret under four distributional objectives |
| Figure 3 | Full Dist-ATE curves for 0.5 versus -0.5 using NFR/CNF |
| Figure 7 | Sample-size sensitivity, with 100 replications at each of seven sample sizes |
| Figure 8 | Bandwidth sensitivity at N=50,000, using the same 100 replications for all seven multipliers |

Figure 3 reports the mean estimate and the pointwise 2.5th-97.5th percentiles across replications. These are empirical variability bands. `paired_policy_differences.csv` gives QTE-based minus Dist-DML regret differences with 95% paired bootstrap intervals (9,999 replication resamples, seed 482017).

![Figure 3. Dist-ATE estimates for 0.5 versus -0.5 using NFR/CNF.](figures/figure3.png)

## 2. Rerun the statistical simulations

```bash
python replicate.py --mode train --cache outputs/models/fresh
```

Use an empty cache directory for a fresh run. This command generates 100 independent samples with 50,000 individuals, 10 covariates, and 100 repeated outcomes per individual, fits the statistical estimators, and recomputes Tables 1-5 and Figure 3. It does not require previously trained checkpoints. Seeds are `921000 + replication`; the modified-mixture treatment assignment and interventions -0.5, 0, and 0.5 are unchanged. Checkpoints and replication results are saved in the specified cache, so repeating the same command resumes completed work.

| Setting | Default |
| --- | --- |
| Cross-fitting | Two folds at the individual level, with equal training and scoring halves |
| NFR | Ordered cubic B-spline coefficients, exact integrated empirical-function loss; basis sizes 5, 9, 15, 25 and learning rates 0.003, 0.001 |
| CNF | Conditional Gaussian base, gated scalar ODE, width 32 and four Runge-Kutta steps |
| Optimization | Adam, batch size 128, weight decay 0.001; learning rate halved every 32 epochs with a floor at one tenth of the initial rate |
| Model selection | Best NFR and CNF checkpoints retained using inner validation within each outer training half; CNF is not refitted |
| Main-table kernel and bandwidth | Epanechnikov; outer-training dose SD times training size to the power -1/5; density floor 0.01 |

Table 4 adds only Dispersion, Upper-tail, and Lower-tail outcomes. Its finite grids use true means and quantiles with linear interpolation, constant tails, and mean calibration. Lower-tail NFR is fitted separately. Table 5 uses the original DGP and a cross-fitted causal CDF regression with the same folds, CNF densities, and bandwidths; the estimated CDF is clipped, projected to monotonicity, and numerically inverted.

The Gaussian-convolved oracle functions, finite-grid oracle errors, and 124 absolute cost pairs in `reference/` are supplied as fixed inputs. The training command recomputes statistical estimates and their errors against these oracle inputs; it does not regenerate every oracle calculation. Costs and policy objectives are not recalibrated. Table 5 regrets and their Monte Carlo SEs are multiplied by 10,000. Means and SEs in every table are computed from replication-level results.

To regenerate the sensitivity experiments:

```bash
python replicate.py --mode sensitivity --cache outputs/models/fresh
```

Figure 7 uses N=1,000, 5,000, 10,000, 30,000, 50,000, 80,000, and 100,000. Figure 8 uses bandwidth multipliers 1/6, 1/4, 1/2, 1, 2, 4, and 6 at N=50,000. Both retain M=100 and use the full-functional plug-in bandwidth selector. NFR is trained over the complete quantile domain; nine quantiles are used only to evaluate the displayed MAE. Lines show replication means and bands show sample SDs. Full-domain integrated absolute errors and MC SEs are also exported. Fixed-M empirical quantile bias can contribute to the large-N error plateau; the plug-in squared-error criterion need not minimize finite-sample MAE.

A fresh full training run is computationally expensive. For a shorter run, add `--reps 2 --output outputs/example` to a training command. Figures 7 and 8 are recomputed by the sensitivity command, rather than by the main training command.

The public repository contains source code and numerical result archives, not the original fitted models. Therefore, it supports rebuilding the published tables and figures from results, or rerunning estimation by training new models. It does not support checking the original model predictions without retraining. The local `--mode check` workflow requires the original checkpoints and matching replication files; it cannot run from a fresh clone alone.
