# Distribution-valued Causal Machine Learning

Simulation code for *Causal Policy Evaluation with Distribution-valued Outcomes under Continuous Interventions*.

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
| `cost_grid_search.csv` | Record of the post hoc cost-grid screening for Table 5 |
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

The five outcome estimators are LFR, AFR, SPLINE, PSR and NFR. The five propensity estimators are Linear Gaussian, Spline Gaussian, CKDE, CL-MultiGPS and CNF.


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
| Figure 3 | `figure3.png` | Dist-ATE curves for 0.5 versus -0.5 using NFR/CNF |

To generate one output, add its name, for example:

```bash
python replicate.py --mode aggregate --target table1
python replicate.py --mode aggregate --target figure3
```

![Figure 3. Dist-ATE estimates for 0.5 versus -0.5 using NFR/CNF.](figures/figure3.png)
