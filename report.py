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


def export(data, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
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
    figure3(data, out)
    print("Saved Table 1-5 and Figure 3 to", out)


def export_sensitivity(size_results, bandwidth_results, output):
    """Plot replication MAE means with sample-SD bands for Figures 7 and 8."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 16,
            "axes.labelsize": 18,
            "axes.titlesize": 18,
            "pdf.fonttype": 42,
        }
    )
    specifications = [
        (7, size_results, "N", "Sample size"),
        (8, bandwidth_results, "factor", "Bandwidth"),
    ]
    for number, results, group_column, label in specifications:
        results.to_csv(output / f"Figure{number}_replications.csv", index=False)
        figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
        summaries = []
        for axis, dose in zip(axes, (-0.5, 0.0, 0.5)):
            subset = results[results["dose"] == dose]
            groups = subset.groupby(group_column, sort=True)
            mean = groups["MAE"].mean()
            deviation = groups["MAE"].std(ddof=1)
            positions = mean.index.to_numpy() if number == 7 else np.arange(len(mean))
            axis.plot(positions, mean, "o-", color="blue")
            axis.fill_between(
                positions, mean - deviation, mean + deviation, color="blue", alpha=0.25
            )
            axis.set(title=f"A={dose:.1f}", xlabel=label, ylabel="MAE")
            axis.grid(alpha=0.25)
            if number == 7:
                axis.set_xticks([0, 25000, 50000, 75000, 100000])
                axis.set_xticklabels(["0", "25k", "50k", "75k", "100k"])
            else:
                axis.set_xticks(positions)
                axis.set_xticklabels(
                    [
                        "$h^*/6$",
                        "$h^*/4$",
                        "$h^*/2$",
                        "$h^*$",
                        "$2h^*$",
                        "$4h^*$",
                        "$6h^*$",
                    ],
                    rotation=45,
                    ha="right",
                )
            for group_value, values in groups:
                summaries.append(
                    {
                        group_column: group_value,
                        "dose": dose,
                        "MAE": values["MAE"].mean(),
                        "SD": values["MAE"].std(ddof=1),
                        "MC_SE": values["MAE"].std(ddof=1) / np.sqrt(len(values)),
                        "IMAE": values["IMAE"].mean(),
                    }
                )
        for extension in ("pdf", "png"):
            figure.savefig(
                output / f"figure{number}.{extension}", dpi=330, bbox_inches="tight"
            )
        plt.close(figure)
        pd.DataFrame(summaries).to_csv(
            output / f"Figure{number}_summary.csv", index=False
        )
