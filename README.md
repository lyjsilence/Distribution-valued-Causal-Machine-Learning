# Distribution-valued Causal Machine Learning

Simulation code for *Causal Policy Evaluation with Distribution-valued Outcomes under Continuous Interventions*.

## Requirements

Use Python 3.12 and XGBoost 3.5.0 to reproduce the XGB-GPS benchmark. The original experiments used Python 3.8.20 and PyTorch 2.3.0+cu118. On Python 3.8, `requirements.txt` selects XGBoost 2.1.4 for compatibility. Its predictions can differ from those of 3.5.0.

```bash
python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

Run commands from the repository root. Training and oracle calculations use CUDA by default; add `--device cpu` to use the CPU.

## Repository structure

| File | Purpose |
| --- | --- |
| `replicate.py` | Commands for data generation, estimation and aggregation |
| `data.py` | Simulation DGPs and oracle distributions |
| `models.py` | NFR and CNF neural networks |
| `training.py` | Nuisance estimation and model selection |
| `estimation.py` | Cross-fitted causal estimates, policy evaluation and the post hoc cost-grid search for Table 5 |
| `report.py` | Tables 1-5 and Figure 3 |
| `figures/figure3.png` | Figure 3 displayed below |

## 1. Generate simulation data

```bash
python replicate.py --mode generate
```

The simulation uses 100 independent replications, each with 50,000 individuals, 10 covariates and 100 repeated outcome observations per individual.


## 2. Run the experiment

```bash
python replicate.py --mode run
```

This command reads the generated samples, fits the nuisance estimators, computes oracle distributions and saves replication results under `outputs/simulation/amise/`. 

The five outcome estimators are LFR, AFR, SPLINE, PSR and NFR. The six propensity estimators are Linear Gaussian, Spline Gaussian, CKDE, CL-MultiGPS, XGB-GPS and CNF.

XGB-GPS fits a separate boosted tree model for each intervention level using Gaussian kernel responses. Within each training fold, validation selects a common kernel bandwidth and tree depth and a separate number of boosting rounds for each level. All 30 combinations use the same dose-specific AMISE bandwidths for Dist-DML.

Run `--mode run` before aggregation to add XGB-GPS to an existing run. The code reuses cached nuisance fits and saves the expanded results as `rNNN_xgb-VERSION.npz`. Use the same XGBoost version for estimation and aggregation.


## 3. Aggregate results

```bash
python replicate.py --mode aggregate
```

The command reads saved replication results and writes the following files to `outputs/paper/`. It does not train models.

| Paper output | Files | Contents |
| --- | --- | --- |
| Table 1 | `table1.csv`, `table1.tex` | Outcome MISE and propensity density RMSE |
| Table 2 | `table2.csv`, `table2.tex` | Dist-ATE MISE for all 30 nuisance combinations |
| Table 3 | `table3.csv`, `table3.tex` | Dist-DR, Dist-IPW and Dist-DML under four nuisance specifications |
| Table 4 | `table4.csv`, `table4.tex` | Finite-quantile reconstruction and Dist-DML functional RMSE |
| Table 5 | `table5.csv`, `table5.tex` | Policy regret under four distributional objectives |
| Figure 3 | `figure3.png` | Dist-ATE curves for 0.5 versus -0.5 using NFR/CNF |

To generate one output, add its name, for example:

```bash
python replicate.py --mode aggregate --target table1
python replicate.py --mode aggregate --target figure3
```

![Figure 3. Dist-ATE estimates for 0.5 versus -0.5 using NFR/CNF.](figures/figure3.png)
