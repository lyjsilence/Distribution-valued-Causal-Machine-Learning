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
| `replicate.py` | Reproduce Table 1–5 and Figure 3 |
| `simulation/data.py` | Synthetic data, treatment assignment, and fixed quantile grids |
| `simulation/models.py`, `simulation/batchnorm.py` | NFR and CNF architectures |
| `simulation/training.py`, `simulation/functional.py`, `simulation/gps.py` | Nuisance training and statistical alternatives |
| `simulation/estimation.py`, `simulation/run.py` | Cross-fitted causal estimation and policy evaluation |
| `simulation/oracle.py` | Gaussian-convolved references and oracle reconstruction |
| `simulation/report.py` | Tables, Monte Carlo SEs, paired intervals, and Figure 3 |
| `reference/` | Archived replication results, oracle functions, and the fixed cost grid |

## 1. Reproduce the tables and figure

```bash
python replicate.py
```

This command aggregates the 100 archived replications and returns **Table 1–5** as CSV and LaTeX files, and **Figure 3** as PNG and PDF files, in `outputs/paper/`. It does not train models.

| Output | Experiment |
| --- | --- |
| Table 1 | Outcome regression MISE and propensity density RMSE |
| Table 2 | Dist-ATE MISE for the 25 nuisance combinations |
| Table 3 | Dist-DR, Dist-IPW, and Dist-DML under four nuisance specifications |
| Table 4 | Oracle finite-quantile reconstruction versus fitted Dist-DML |
| Table 5 | Statistical policy regret under four distributional objectives |
| Figure 3 | Full Dist-ATE curves for 0.5 versus −0.5 using NFR/CNF |

Figure 3 reports the mean estimate and the pointwise 2.5th–97.5th percentiles across replications. These are empirical variability bands. `paired_policy_differences.csv` gives QTE-based minus Dist-DML regret differences with 95% paired bootstrap intervals (9,999 replication resamples, seed 482017).

![Figure 3. Dist-ATE estimates for 0.5 versus −0.5 using NFR/CNF.](figures/figure3.png)

## 2. Run the simulations

```bash
python replicate.py --mode train
```

The command generates 100 independent samples with 50,000 individuals, 10 covariates, and 100 repeated outcomes per individual. Seeds are `921000 + replication`. It uses the modified-mixture treatment assignment and interventions −0.5, 0, and 0.5. Existing files in `outputs/models/` are reused; only missing models or replications are fitted.

| Setting | Default |
| --- | --- |
| Cross-fitting | Two folds at the individual level, with equal training and scoring halves |
| NFR | Ordered cubic B-spline coefficients, exact integrated empirical-function loss; basis sizes 5, 9, 15, 25 and learning rates 0.003, 0.001 |
| CNF | Conditional Gaussian base, gated scalar ODE, width 32 and four Runge–Kutta steps |
| Optimization | Adam, batch size 128, weight decay 0.001; learning rate halved every 32 epochs with a floor at one tenth of the initial rate |
| Model selection | Inner validation within each outer training half; best NFR validation checkpoint retained; CNF refitted for the selected epochs |
| Kernel and bandwidth | Epanechnikov; outer-training dose SD times training size to the power −1/5; density floor 0.01 |

Table 4 adds only Dispersion, Upper-tail, and Lower-tail outcomes. Its finite grids use true means and quantiles with linear interpolation, constant tails, and the existing mean calibration. Lower-tail NFR is fitted separately. Table 5 uses the original DGP and a cross-fitted causal CDF regression with the same folds, CNF densities, and bandwidths; the estimated CDF is clipped, projected to monotonicity, and numerically inverted.

The Gaussian-convolved oracle functions and 124 absolute cost pairs in `reference/` are fixed inputs for the reported simulations. They are reused when retraining; costs and policy objectives are not recalibrated. Table 5 regrets and their Monte Carlo SEs are multiplied by 10,000. Means and SEs in every table are computed from replication-level results. Retraining may differ numerically across hardware and random minibatch execution; the archived results reproduce the reported entries.

For a shorter run, use `--reps 1 --output outputs/example`. To check saved models without retraining, use:

```bash
python replicate.py --mode check --cache outputs/models --device cpu
```

This checks the first and last saved replications on a small set of inputs, then regenerates the tables and figure from the archived results.
