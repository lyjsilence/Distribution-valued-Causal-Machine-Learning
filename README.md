# Distribution-valued Causal Machine Learning

Simulation code for *Causal Policy Evaluation with Distribution-valued Outcomes under Continuous Interventions*. The code reproduces Tables 1-5 and Figure 3.

## Requirements

Python 3.8.20 and PyTorch 2.3.0+cu118 were used for the reported experiments. Other package versions are listed in `requirements.txt`.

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
| `estimation.py` | Cross-fitted causal estimates and policy evaluation |
| `report.py` | Tables 1-5 and Figure 3 |
| `cost_grid.csv` | The 124 fixed cost pairs used in Table 5 |
| `figures/figure3.png` | Figure 3 displayed below |

## 1. Generate simulation data

```bash
python replicate.py --mode generate
```

The simulation uses 100 independent replications, each with 50,000 individuals, 10 covariates and 100 repeated outcome observations per individual. Replication seeds are `921000 + replication`, with replication IDs 0-99. Treatment follows the conditional Gaussian mixture in the paper. The intervention levels are -0.5, 0 and 0.5.

Common covariates, treatments, latent draws and outcome noise are saved to `data/rNNN.npz`. The original DGP and the Dispersion, Upper-tail and Lower-tail DGPs use these same draws. The observed treatment mean is held fixed across interventions in the original DGP.

## 2. Run the experiment

```bash
python replicate.py --mode run
```

This command reads the generated samples, fits the nuisance estimators, computes oracle distributions and saves replication results under `outputs/simulation/`. The five outcome estimators are LFR, AFR, SPLINE, PSR and NFR. The five propensity estimators are Linear Gaussian, Spline Gaussian, CKDE, CL-MultiGPS and CNF.

All causal estimators use two-fold cross-fitting at the individual level. Model selection uses an inner validation split within each outer training fold. NFR retains its best validation checkpoint. CNF selects the epoch count by validation, then fits on the full outer training fold. The kernel is Epanechnikov, the bandwidth is the outer-training treatment standard deviation times the training size to the power -1/5, and the density floor is 0.01.

The Table 4 DGPs have separate NFR fits and share the original treatment models. Their finite-quantile comparisons use oracle means and quantiles, linear interpolation, constant tails and mean calibration. Table 5 compares consumer-level and population-level policy objectives using the fixed costs in `cost_grid.csv`.

Completed models and replications are reused. To run in separate directories, pass `--data-dir data/new_run --cache outputs/new_run` to the corresponding commands. The full 100-replication run requires substantial computation. For a shorter run, use the same `--reps 2` option in all three steps.

Networks are fitted one at a time. Fresh results can vary with stochastic optimization and the computing environment; rerunning does not guarantee identical last digits in the printed tables.

## 3. Aggregate results

```bash
python replicate.py --mode aggregate
```

The command reads saved replication results and writes the following files to `outputs/paper/`. It does not train models.

| Paper output | Files | Contents |
| --- | --- | --- |
| Table 1 | `table1.csv`, `table1.tex` | Outcome MISE and propensity density RMSE |
| Table 2 | `table2.csv`, `table2.tex` | Dist-ATE MISE for all 25 nuisance combinations |
| Table 3 | `table3.csv`, `table3.tex` | Dist-DR, Dist-IPW and Dist-DML under four nuisance specifications |
| Table 4 | `table4.csv`, `table4.tex` | Finite-quantile reconstruction and Dist-DML functional RMSE |
| Table 5 | `table5.csv`, `table5.tex` | Policy regret under four distributional objectives |
| Figure 3 | `figure3.png`, `figure3.pdf`, `figure3.csv` | Dist-ATE curves for 0.5 versus -0.5 using NFR/CNF |

To generate one output, add its name, for example:

```bash
python replicate.py --mode aggregate --target table1
python replicate.py --mode aggregate --target figure3
```

Tables report means and Monte Carlo standard errors across replications. Table 1 scales outcome MISE by 1,000; Tables 2 and 3 scale MISE by 10,000; Table 4 reports pooled functional RMSE; Table 5 scales regret and its standard error by 10,000. Functional errors average the three intervention contrasts, (0, -0.5), (0.5, -0.5) and (0.5, 0). Figure 3 shows mean estimates and pointwise 2.5th-97.5th percentiles across replications.

![Figure 3. Dist-ATE estimates for 0.5 versus -0.5 using NFR/CNF.](figures/figure3.png)

