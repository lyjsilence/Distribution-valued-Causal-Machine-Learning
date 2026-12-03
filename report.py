"Tables, Monte Carlo summaries, and manuscript figures."

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from estimation import policy_regret

OUTCOMES = ("LFR", "AFR", "SPLINE", "PSR", "NFR")

GPS = ("Linear Gaussian", "Spline Gaussian", "CKDE", "CL-MultiGPS", "CNF")

OBJECTIVES = (
    "Mean",
    "Lower-decile average",
    "Upper-decile average",
    "Interdecile range",
)


def summarize(x):
    return (x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x)))


def entry(x, se, decimals=4, se_decimals=None):
    se_decimals = decimals if se_decimals is None else se_decimals
    return f"${x:.{decimals}f}" + "\\pm" + f"{se:.{se_decimals}f}$"


def table(out, number, caption, headers, rows, notes="", top=""):
    text = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{" + caption + "}",
        "\\label{tab:simulation-" + str(number) + "}",
        "\\small",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{l" + "c" * (len(headers) - 1) + "}",
        "\\toprule",
    ]
    if top:
        text.append(top)
    text += [" & ".join(headers) + " \\\\", "\\midrule"]
    text += [" & ".join(row) + " \\\\" for row in rows]
    text += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\par\\smallskip",
        "\\begin{minipage}{\\linewidth}",
        "\\footnotesize " + notes,
        "\\end{minipage}",
        "\\end{table}",
    ]
    (out / f"table{number}.tex").write_text("\n".join(text) + "\n", encoding="utf-8")


def figure3(data, out):
    q = data["quantiles"]
    curves = data["figure"]
    truth = data["figure_truth"].mean(0)
    lo, hi = np.quantile(curves, [0.025, 0.975], axis=0)
    mean = curves.mean(0)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 14,
            "axes.labelsize": 16,
            "axes.titlesize": 16,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 11,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(14.5, 4.4), sharex=True, sharey=True, constrained_layout=True
    )
    limits = (float(min(lo.min(), truth.min())), float(max(hi.max(), truth.max())))
    margin = (limits[1] - limits[0]) * 0.05
    for j, ax in enumerate(axes):
        ax.fill_between(
            q,
            lo[j],
            hi[j],
            color="#88B6D8",
            alpha=0.38,
            label="Empirical 95% variability band",
        )
        ax.plot(q, truth, "k--", lw=2, label="Mean ground truth")
        ax.plot(q, mean[j], color="#286A98", lw=2, label="Mean estimate")
        ax.set(
            title=("Dist-DR", "Dist-IPW", "Dist-DML")[j],
            xlabel="Quantile index",
            xlim=(0, 1),
            ylim=(limits[0] - margin, limits[1] + margin),
        )
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("Distributional treatment effect")
    axes[0].legend(loc="best", frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure3.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(
        dict(
            quantile=q,
            ground=truth,
            **{
                name + suffix: values[j]
                for j, name in enumerate(("DR", "IPW", "DML"))
                for suffix, values in (("_mean", mean), ("_q025", lo), ("_q975", hi))
            },
        )
    ).to_csv(out / "figure3.csv", index=False)


def export_table1(data, out):
    n = len(data["outcome_loss"])
    notes = f"Mean $\\pm$ Monte Carlo SE over {n} paired replications."
    om, os = summarize(data["outcome_loss"] * 1000)
    gm, gs = summarize(data["gps_loss"])
    pd.DataFrame(
        [
            dict(panel="Outcome", model=name, mean=om[i], MC_SE=os[i], scale=1000)
            for i, name in enumerate(OUTCOMES)
        ]
        + [
            dict(panel="GPS", model=name, mean=gm[i], MC_SE=gs[i], scale=1)
            for i, name in enumerate(GPS)
        ]
    ).to_csv(out / "table1.csv", index=False)
    rows = [
        ["Outcome MISE ($\\times10^3$)"] + [entry(x, s) for x, s in zip(om, os)],
        ["\\multicolumn{6}{c}{Panel B: Generalized propensity density}"],
        ["Metric", *GPS],
        ["RMSE"] + [entry(x, s) for x, s in zip(gm, gs)],
    ]
    table(
        out,
        1,
        "Comparison of nuisance estimation accuracy.",
        ["Metric", *OUTCOMES],
        rows,
        notes,
        "\\multicolumn{6}{c}{Panel A: Outcome regression} \\\\",
    )


def export_table2(data, out):
    n = len(data["outcome_loss"])
    notes = f"Mean $\\pm$ Monte Carlo SE over {n} paired replications."
    mean, se = summarize(data["crossed_loss"] * 10000)
    rows = [
        [name] + [entry(mean[i, j], se[i, j], se_decimals=5) for j in range(5)]
        for i, name in enumerate(OUTCOMES)
    ]
    table(
        out,
        2,
        "Dist-ATE estimation accuracy (MISE $\\times10^4$) under different combinations of nuisance estimators.",
        ["Outcome estimator", *GPS],
        rows,
        notes + " Equal weight is given to all three intervention contrasts.",
    )
    pd.DataFrame(
        [
            dict(outcome=oname, GPS=gname, MISE=mean[i, j], MC_SE=se[i, j], scale=10000)
            for i, oname in enumerate(OUTCOMES)
            for j, gname in enumerate(GPS)
        ]
    ).to_csv(out / "table2.csv", index=False)


def export_table3(data, out):
    n = len(data["outcome_loss"])
    notes = f"Mean $\\pm$ Monte Carlo SE over {n} paired replications."
    mean, se = summarize(data["framework_loss"] * 10000)
    settings = (
        ("NFR", "CNF"),
        ("NFR", "Linear Gaussian"),
        ("LFR", "CNF"),
        ("LFR", "Linear Gaussian"),
    )
    rows = [
        [*names] + [entry(mean[i, j], se[i, j], se_decimals=5) for j in range(3)]
        for i, names in enumerate(settings)
    ]
    table(
        out,
        3,
        "Comparison of distributional causal estimators (MISE $\\times10^4$).",
        ["Outcome estimator", "GPS estimator", "Dist-DR", "Dist-IPW", "Dist-DML"],
        rows,
        notes,
    )
    pd.DataFrame(
        [
            dict(
                outcome=names[0],
                GPS=names[1],
                estimator=method,
                MISE=mean[i, j],
                MC_SE=se[i, j],
                scale=10000,
            )
            for i, names in enumerate(settings)
            for j, method in enumerate(("Dist-DR", "Dist-IPW", "Dist-DML"))
        ]
    ).to_csv(out / "table3.csv", index=False)


def export_table4(data, out):
    n = len(data["outcome_loss"])
    notes = f"Mean $\\pm$ Monte Carlo SE over {n} paired replications."
    ise = data["grid_loss"]
    mean = np.sqrt(ise.mean(0))
    se = ise.std(0, ddof=1) / (2 * np.sqrt(n) * mean)
    rows = [
        [name] + [entry(mean[i, j], se[i, j], se_decimals=5) for j in range(4)]
        for i, name in enumerate(("Dispersion", "Upper tail", "Lower tail"))
    ]
    table(
        out,
        4,
        "Functional estimation error under different quantile-grid representations and Dist-DML.",
        ["DGP", "Mean + Upper-5", "Mean + Lower-5", "Mean + Uniform-5", "Dist-DML"],
        rows,
        notes
        + " Pooled functional RMSE is the square root of mean contrast-averaged ISE; its MC SE uses the replication delta method. The finite grids use oracle means and quantiles; Dist-DML also incorporates estimation error.",
    )
    pd.DataFrame(
        [
            dict(DGP=name, method=method, FRMSE=mean[i, j], MC_SE=se[i, j])
            for i, name in enumerate(("Dispersion", "Upper tail", "Lower tail"))
            for j, method in enumerate(
                ("Mean + Upper-5", "Mean + Lower-5", "Mean + Uniform-5", "Dist-DML")
            )
        ]
    ).to_csv(out / "table4.csv", index=False)


def export_table5(data, out):
    n = len(data["outcome_loss"])
    notes = f"Mean $\\pm$ Monte Carlo SE over {n} paired replications."
    regret, actions = policy_regret(
        data["policy_estimates"], data["policy_truth"], data["parameters"]
    )
    means = regret.mean(-1)
    mean, se = summarize(means * 10000)
    rows = [
        [label]
        + [entry(mean[j, o, m], se[j, o, m]) for o in range(2) for m in range(2)]
        for j, label in enumerate(OBJECTIVES)
    ]
    table(
        out,
        5,
        "Policy regret ($\\times10^4$) under consumer-level and population-level objectives.",
        ["Objective", "Dist-DML", "QTE-based", "Dist-DML", "QTE-based"],
        rows,
        notes
        + " Both recommendations are evaluated under the same true objective within each column group. The identical fixed 124 costs are averaged within each replication. Both regret and MC SE are multiplied by $10^4$.",
        "& \\multicolumn{2}{c}{Consumer-level objective} & \\multicolumn{2}{c}{Population-level objective} \\\\"
        + "\n"
        + "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
    )
    pd.DataFrame(
        [
            dict(
                objective=label,
                target=target,
                method=method,
                regret=mean[j, o, m],
                MC_SE=se[j, o, m],
                scale=10000,
            )
            for j, label in enumerate(OBJECTIVES)
            for o, target in enumerate(("Consumer-level", "Population-level"))
            for m, method in enumerate(("Dist-DML", "QTE-based"))
        ]
    ).to_csv(out / "table5.csv", index=False)
    rows = []
    rng = np.random.default_rng(482017)
    boot = rng.multinomial(n, np.full(n, 1 / n), size=9999) / n
    for j, label in enumerate(OBJECTIVES):
        for o, target in enumerate(("Consumer-level", "Population-level")):
            delta = (means[:, j, o, 1] - means[:, j, o, 0]) * 10000
            avg, stderr = summarize(delta)
            ci = np.quantile(boot @ delta, [0.025, 0.975])
            rows.append(
                dict(
                    objective=label,
                    target=target,
                    difference=avg,
                    MC_SE=stderr,
                    CI95_lower=ci[0],
                    CI95_upper=ci[1],
                    scale=10000,
                )
            )
    pd.DataFrame(rows).to_csv(out / "paired_policy_differences.csv", index=False)
    pd.DataFrame(
        [
            dict(
                rep=r,
                objective=label,
                target=target,
                method=method,
                regret=means[r, j, o, m],
            )
            for r in range(n)
            for j, label in enumerate(OBJECTIVES)
            for o, target in enumerate(("Consumer-level", "Population-level"))
            for m, method in enumerate(("Dist-DML", "QTE-based"))
        ]
    ).to_csv(out / "policy_replications.csv", index=False)


def export(data, out, target="all"):
    """Write the requested manuscript output from locally computed replication results."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "table1": export_table1,
        "table2": export_table2,
        "table3": export_table3,
        "table4": export_table4,
        "table5": export_table5,
    }
    for name, write in tables.items():
        if target in ("all", name):
            write(data, out)
    if target in ("all", "figure3"):
        figure3(data, out)
    print("Saved", "Tables 1-5 and Figure 3" if target == "all" else target, "to", out)
