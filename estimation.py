"Cross-fitted distributional effects, policy evaluation, and simulation workflows."

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
from sklearn.isotonic import isotonic_regression
import torch

from data import (
    CONTRASTS,
    DOSES,
    cdf_scores,
    conditional_reference,
    density,
    folds,
    outcome,
    quadrature,
    sample,
)
from training import (
    cnf_density,
    design,
    fit_cnf,
    fit_features,
    fit_gps,
    fit_nfr,
    fit_statistical,
    hidden_features,
    load_cnf,
    load_nfr,
    nfr_coefficients,
    predict_statistical,
    space,
)


def kernel(h, a, observed):
    value = (observed - a) / h
    return 0.75 * np.maximum(0, 1 - value**2) / h


def weights(sample_data, training_indices, heldout, density):
    h = sample_data[training_indices, -1].std() * len(training_indices) ** (-0.2)
    return np.array(
        [kernel(h, a, sample_data[heldout, -1]) for a in DOSES]
    ) / np.maximum(density, 0.01)


def functional_scores(coefficients, empirical):
    """Integrate consumer-level quantile functions for the four policy objectives."""
    m = empirical.shape[1]
    edges = np.arange(m + 1) / m
    value = np.zeros((4, 3))
    for j, (lo, hi) in enumerate(((0.0, 1.0), (0.0, 0.1), (0.9, 1.0))):
        step = np.maximum(0, np.minimum(hi, edges[1:]) - np.maximum(lo, edges[:-1])) / (
            hi - lo
        )
        value[j] = empirical @ step
        for v, coef in coefficients:
            anti = space(v, m).spline.antiderivative()
            value[j] += coef @ (anti(hi) - anti(lo)) / (hi - lo)
    index = np.searchsorted(edges[1:], [0.1, 0.9], side="left").clip(0, m - 1)
    value[3] = empirical[:, index[1]] - empirical[:, index[0]]
    for v, coef in coefficients:
        value[3] += coef @ (
            space(v, m).evaluate([0.9])[0] - space(v, m).evaluate([0.1])[0]
        )
    return value


def empirical_cdf(outcomes, grid):
    return (
        np.stack([np.searchsorted(row, grid, side="right") for row in outcomes])
        / outcomes.shape[1]
    )


def fit_cdf(sample_data, outcomes, training_indices, feature_model):
    features, transform = design(sample_data[training_indices], 5)
    hidden = np.concatenate(
        [
            hidden_features(feature_model, part)
            for part in np.array_split(
                sample_data[training_indices], max(1, len(training_indices) // 1024)
            )
        ]
    )
    features = np.column_stack((features, hidden))
    center = features.mean(0)
    scale = features.std(0).clip(0.01)
    center[0] = 0
    scale[0] = 1
    features = (features - center) / scale
    grid = np.linspace(-6, 8, 1401)
    target = empirical_cdf(outcomes[training_indices], grid)
    penalty = np.eye(features.shape[1]) * 10
    penalty[0, 0] = 0
    coef = cho_solve(cho_factor(features.T @ features + penalty), features.T @ target)
    return dict(
        coefficients=coef, transform=transform, center=center, scale=scale, grid=grid
    )


def cdf_contribution(saved, feature_model, sample_data, outcomes, heldout, ww):
    grid = saved["grid"]
    contribution = np.zeros((3, len(grid)))
    for start in range(0, len(heldout), 512):
        rows = heldout[start : start + 512]
        observed = empirical_cdf(outcomes[rows], grid)
        for ai, a in enumerate(DOSES):
            raw = sample_data[rows].copy()
            raw[:, -1] = a
            features = design(raw, 5, saved["transform"])[0]
            features = (
                np.column_stack((features, hidden_features(feature_model, raw)))
                - saved["center"]
            ) / saved["scale"]
            mu = np.clip(features @ saved["coefficients"], 0, 1)
            contribution[ai] += (
                mu + ww[ai, start : start + len(rows), None] * (observed - mu)
            ).sum(0) / len(sample_data)
    return contribution


def project_cdf(raw):
    result = []
    for row in raw:
        value = np.clip(row, 0, 1)
        value[0] = 0
        value[-1] = 1
        result.append(isotonic_regression(value))
    return np.array(result)


def population_scores(raw, grid):
    """Project causal CDF estimates and evaluate the four population-level objectives."""
    return np.stack([cdf_scores(row, grid) for row in project_cdf(raw)], axis=1)


def policies(scores, parameters):
    """Select the lowest intervention among numerical ties in net policy value."""
    t = DOSES + 0.5
    costs = parameters[:, :1] * t + parameters[:, 1:] * t * t
    values = scores[..., None, :] - costs
    tolerance = (
        1e-10 * np.maximum(1, np.max(abs(scores), axis=(-2, -1)))[..., None, None, None]
    )
    return np.argmax(values >= values.max(-1, keepdims=True) - tolerance, axis=-1)


def policy_regret(estimates, truth, parameters):
    """Evaluate both recommendations under each common true policy objective."""
    actions = policies(estimates, parameters)
    t = DOSES + 0.5
    costs = parameters[:, :1] * t + parameters[:, 1:] * t * t
    values = truth[..., None, :] - costs
    result = np.empty((*truth.shape[:2], 2, 2, len(parameters)))
    for objective in range(2):
        for method in range(2):
            selected = np.take_along_axis(
                values[:, :, objective], actions[:, :, method, :, None], axis=-1
            )[..., 0]
            result[:, :, objective, method] = np.maximum(
                0, values[:, :, objective].max(-1) - selected
            )
    return (result, actions)


def pooled_loss(estimate, truth, w):
    error = np.stack(
        [
            estimate[..., a, :] - estimate[..., b, :] - (truth[a] - truth[b])
            for a, b in CONTRASTS
        ],
        axis=-2,
    )
    return (error**2 @ w).mean(-1)


def nuisance(rep, fold, sample_data, outcomes, split, directory, device, original=True):
    directory.mkdir(parents=True, exist_ok=True)
    nfrfile = directory / f"nfr_r{rep:03d}_f{fold}.pt"
    if not nfrfile.exists():
        torch.save(
            fit_nfr(sample_data, outcomes, split, 17003 + fold + 1009 * rep, device),
            nfrfile,
        )
    nfr = torch.load(nfrfile, map_location="cpu")
    model = load_nfr(nfr, device)
    cnffile = directory.parent / "gps" / f"cnf_r{rep:03d}_f{fold}.pt"
    cnffile.parent.mkdir(exist_ok=True)
    if not cnffile.exists():
        torch.save(
            fit_cnf(sample_data, split, 17003 + fold + 1009 * rep, device), cnffile
        )
    cnf = torch.load(cnffile, map_location="cpu")
    cnfmodel = load_cnf(cnf, device)
    statistical = []
    if original:
        for name in ("LFR", "AFR", "SPLINE", "GCV"):
            file = directory / f"{name}_r{rep:03d}_f{fold}.joblib"
            if not file.exists():
                joblib.dump(fit_statistical(name, sample_data, outcomes, split), file)
            statistical.append(joblib.load(file))
    return (nfr, model, cnf, cnfmodel, statistical)


def fit_original(rep, sample_data, outcomes, cache, device):
    q, w = quadrature()
    n = len(sample_data)
    m = outcomes.shape[1]
    index = np.searchsorted(np.arange(1, m + 1) / m, q, side="left").clip(0, m - 1)
    dr = np.zeros((5, 3, len(q)))
    ipw = np.zeros_like(dr)
    dml = np.zeros((5, 5, 3, len(q)))
    truth = np.zeros((3, len(q)))
    loss = np.zeros(5)
    gps_loss = np.zeros(5)
    terms = []
    empirical = np.zeros((3, m))
    cdf = np.zeros((3, 1401))
    for fold, (split, heldout) in enumerate(folds(rep, n)):
        nfr, model, cnf, cnfmodel, statistical = nuisance(
            rep, fold, sample_data, outcomes, split, cache / "original", device
        )
        evals = []
        for a in DOSES:
            raw = sample_data[heldout].copy()
            raw[:, -1] = a
            evals.append(raw)
        file = cache / "gps" / f"density_r{rep:03d}_f{fold}.npz"
        if file.exists():
            with np.load(file) as f:
                gps = f["density"]
        else:
            gps = np.concatenate(
                (
                    fit_gps(sample_data, split, evals),
                    np.array(
                        [cnf_density(cnf, cnfmodel, raw, device) for raw in evals]
                    )[None],
                )
            )
            np.savez_compressed(file, density=gps)
        ww = np.array([weights(sample_data, split[2], heldout, p) for p in gps])
        exact = np.array(
            [
                density(sample_data[heldout, :10], np.full(len(heldout), a))
                for a in DOSES
            ]
        )
        gps_loss += np.sum((gps - exact) ** 2, axis=(1, 2)) / (3 * n)
        coefficients = np.zeros((3, nfr["v"]))
        for start in range(0, len(heldout), 64):
            rows = heldout[start : start + 64]
            ref = conditional_reference(
                sample_data[rows, :10], sample_data[:, -1].mean(), q, device=device
            )
            truth += ref.sum(1) / n
            for ai, a in enumerate(DOSES):
                raw = sample_data[rows].copy()
                raw[:, -1] = a
                coeff = nfr_coefficients(nfr, model, raw, device)
                mu = []
                for saved in statistical:
                    value = predict_statistical(saved, raw)
                    mu.append(
                        value[:, index]
                        if saved["response"] == "step"
                        else value @ space(saved["v"], m).evaluate(q).T
                    )
                mu = np.array(mu + [coeff @ space(nfr["v"], m).evaluate(q).T])
                loss += np.sum((mu - ref[ai]) ** 2 @ w, axis=1) / (3 * n)
                local = ww[:, ai, start : start + len(rows)]
                observed = outcomes[rows][:, index]
                dr[:, ai] += mu.sum(1) / n
                ipw[:, ai] += local @ observed / n
                dml[:, :, ai] += (
                    mu.sum(1)[:, None, :] / n
                    + np.einsum("gn,onq->ogq", local, observed[None] - mu) / n
                )
                coefficients[ai] += (coeff * (1 - local[4, :, None])).sum(0) / n
        terms.append((nfr["v"], coefficients))
        empirical += ww[4] @ outcomes[heldout] / n
        file = cache / "original" / f"cdf_r{rep:03d}_f{fold}.npz"
        if file.exists():
            with np.load(file) as f:
                cdf += f["contribution"]
        else:
            featurefile = cache / "original" / f"features_r{rep:03d}_f{fold}.pt"
            if not featurefile.exists():
                torch.save(
                    fit_features(
                        sample_data, outcomes, split, 17003 + fold + 1009 * rep, device
                    ),
                    featurefile,
                )
            feature_model = torch.load(featurefile, map_location="cpu")
            saved = fit_cdf(sample_data, outcomes, split[2], feature_model)
            contribution = cdf_contribution(
                saved, feature_model, sample_data, outcomes, heldout, ww[4]
            )
            np.savez_compressed(file, contribution=contribution)
            cdf += contribution
    framework = np.stack(
        [
            np.stack((dr[o], ipw[g], dml[o, g]))
            for o, g in ((4, 4), (4, 0), (0, 4), (0, 0))
        ]
    )
    scores = np.stack(
        (
            functional_scores(terms, empirical),
            population_scores(cdf, np.linspace(-6, 8, 1401)),
        ),
        axis=1,
    )
    return dict(
        outcome_loss=loss,
        gps_loss=np.sqrt(gps_loss),
        crossed_loss=pooled_loss(dml, truth, w),
        framework_loss=pooled_loss(framework, truth, w),
        figure=framework[0, :, 2] - framework[0, :, 0],
        figure_truth=truth[2] - truth[0],
        policy_estimates=scores,
    )


def fit_grid(rep, sample_data, outcomes, case, cache, reference, device):
    q = reference["quantiles"]
    estimate = np.zeros((3, len(q)))
    n = len(sample_data)
    index = np.searchsorted(np.arange(1, 101) / 100, q, side="left").clip(0, 99)
    for fold, (split, heldout) in enumerate(folds(rep, n)):
        nfr, model, cnf, cnfmodel, _ = nuisance(
            rep, fold, sample_data, outcomes, split, cache / case, device, False
        )
        gps = np.load(cache / "gps" / f"density_r{rep:03d}_f{fold}.npz")["density"][4]
        ww = weights(sample_data, split[2], heldout, gps)
        for ai, a in enumerate(DOSES):
            raw = sample_data[heldout].copy()
            raw[:, -1] = a
            coeff = nfr_coefficients(nfr, model, raw, device)
            local = (coeff * (1 - ww[ai, :, None])).sum(0) / n
            estimate[ai] += (
                local @ space(nfr["v"]).evaluate(q).T
                + (ww[ai] @ outcomes[heldout] / n)[index]
            )
    return estimate


def train(reference, grid_reference, cache, reps=100, device="cuda"):
    """Reuse completed replications and fit only missing models for Tables 1--5."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    cases = ("dispersion", "upper_tail", "lower_tail")
    results = []
    for rep in range(reps):
        file = cache / f"r{rep:03d}.npz"
        if file.exists():
            with np.load(file) as f:
                results.append({k: f[k] for k in f.files})
            continue
        sample_data, u, base, noise = sample(rep)
        result = fit_original(
            rep, sample_data, outcome(sample_data, u, base, noise), cache, device
        )
        gridloss = reference["grid_loss"][rep].copy()
        for ci, case in enumerate(cases):
            estimate = fit_grid(
                rep,
                sample_data,
                outcome(sample_data, u, base, noise, case),
                case,
                cache,
                grid_reference,
                device,
            )
            gridloss[ci, 3] = pooled_loss(
                estimate, grid_reference["truth"][rep, ci], grid_reference["weights"]
            )
        result["grid_loss"] = gridloss
        np.savez_compressed(file, **result)
        results.append(result)
        print("Replication", rep + 1, "of", reps, flush=True)
    output = {k: np.stack([r[k] for r in results]) for k in results[0]}
    for key in ("quantiles", "weights", "parameters"):
        output[key] = reference[key]
    output["policy_truth"] = reference["policy_truth"][:reps]
    return output


BANDWIDTH_FACTORS = np.array([1 / 6, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 6.0])


@lru_cache(None)
def spline_geometry(v, m=100):
    knots = np.r_[np.zeros(3), np.linspace(0, 1, v - 2), np.ones(3)]
    spline = BSpline(knots, np.eye(v), 3, extrapolate=False)
    anti = spline.antiderivative()
    H = np.diff(anti(np.arange(m + 1) / m), axis=0)
    q, w = joint_quadrature((v,), m)
    B = spline(q)
    G = B.T @ (w[:, None] * B)
    return (spline, G, H)


@lru_cache(None)
def joint_quadrature(bases, m=100):
    edges = np.unique(
        np.concatenate(
            [np.arange(m + 1) / m] + [np.linspace(0, 1, v - 2) for v in bases]
        )
    )
    x, w = np.polynomial.legendre.leggauss(4)
    q = np.concatenate(
        [(lo + hi) / 2 + (hi - lo) * x / 2 for lo, hi in zip(edges[:-1], edges[1:])]
    )
    ww = np.concatenate([(hi - lo) * w / 2 for lo, hi in zip(edges[:-1], edges[1:])])
    return (q, ww)


@lru_cache(None)
def spline_cross_gram(v, k, m=100):
    q, w = joint_quadrature(tuple(sorted(set((v, k)))), m)
    return spline_geometry(v, m)[0](q).T @ (w[:, None] * spline_geometry(k, m)[0](q))


def function_norm(coefficients, empirical):
    m = len(empirical)
    value = np.mean(empirical**2)
    for v, coef in coefficients:
        value += 2 * float(coef @ (empirical @ spline_geometry(v, m)[2]))
        for k, other in coefficients:
            value += float(coef @ spline_cross_gram(v, k, m) @ other)
    return float(value)


def score_moments(a, h, folds, n):
    coefficients = []
    empirical = np.zeros(100)
    individual_second = 0.0
    for f in folds:
        v = f["v"]
        coef = f["coefficients"][a]
        y = f["y"]
        w = kernel(h, DOSES[a], f["A"]) / np.maximum(f["density"][a], 0.01)
        local = (coef * (1 - w[:, None])).sum(0) / n
        empirical += w @ y / n
        coefficients.append((v, local))
        A = f["mu_norm"][a]
        B = f["mu_cross"][a]
        D = f["outcome_norm"]
        individual_second += (
            float(np.sum((1 - w) ** 2 * A + 2 * w * (1 - w) * B + w * w * D)) / n
        )
    variance = individual_second - function_norm(coefficients, empirical)
    return (coefficients, empirical, max(0.0, variance))


def prepare_sensitivity_fold(coefficients, basis, y, a, density):
    _, G, H = spline_geometry(basis, y.shape[1])
    C = y @ H
    mu_norm = np.sum(coefficients @ G * coefficients, axis=-1)
    mu_cross = np.sum(coefficients * C[None], axis=-1)
    return dict(
        v=basis,
        coefficients=coefficients,
        y=y,
        A=a,
        density=density,
        mu_norm=mu_norm,
        mu_cross=mu_cross,
        outcome_norm=np.mean(y * y, axis=1),
    )


def evaluate_function(coefficients, empirical, q):
    values = empirical[
        np.searchsorted(np.arange(1, 101) / 100, q, side="left").clip(0, 99)
    ].copy()
    for v, c in coefficients:
        values += c @ spline_geometry(v)[0](q).T
    return values


def bandwidth_sensitivity(folds, assignment, q, factors=BANDWIDTH_FACTORS):
    n = len(assignment)
    h0 = float(np.std(assignment) * n ** (-0.2))
    selected = []
    diagnostics = []
    curves = np.empty((len(factors), 3, len(q)))
    for ai, a in enumerate(DOSES):
        c1, e1, var = score_moments(ai, h0, folds, n)
        c2, e2, _ = score_moments(ai, 2 * h0, folds, n)
        denominator = 3 * h0 * h0
        bc = [(v, (b - c) / denominator) for (v, c), (_, b) in zip(c1, c2)]
        be = (e2 - e1) / denominator
        B2 = max(0.0, function_norm(bc, be))
        C = h0 * var
        if B2 <= 0 or not np.isfinite(B2 + C):
            raise FloatingPointError("Undefined integrated bandwidth plug-in")
        hstar = (C / (4 * n * B2)) ** 0.2
        selected.append(hstar)
        diagnostics.append(
            dict(
                dose=float(a),
                N=n,
                pilot_bandwidth=h0,
                integrated_bias_squared=B2,
                integrated_C=C,
                selected_bandwidth=hstar,
            )
        )
        for j, factor in enumerate(factors):
            c, e, _ = score_moments(ai, hstar * factor, folds, n)
            curves[j, ai] = evaluate_function(c, e, q)
    return (np.array(selected), curves, diagnostics)


def train_sensitivity(
    cache,
    repetitions=100,
    sizes=(1000, 5000, 10000, 30000, 50000, 80000, 100000),
    device="cuda",
):
    """Fit missing NFR/CNF pairs and reuse each fit across bandwidth choices."""
    cache = Path(cache)
    quantiles, integration_weights = quadrature()
    evaluation = np.r_[quantiles, np.arange(1, 10) / 10]
    size_rows = []
    bandwidth_rows = []
    for size in sizes:
        directory = cache / "sensitivity" / f"N{size}"
        directory.mkdir(parents=True, exist_ok=True)
        models = cache if size == 50000 else directory
        factors = BANDWIDTH_FACTORS if size == 50000 else np.array([1.0])
        for replication in range(repetitions):
            result_file = directory / f"r{replication:03d}.npz"
            if result_file.exists():
                with np.load(result_file) as saved:
                    result = dict(saved)
            else:
                sample_data, latent, baseline, noise = sample(replication, n=size)
                outcomes = outcome(sample_data, latent, baseline, noise)
                fold_predictions = []
                for fold, (split, heldout) in enumerate(folds(replication, size)):
                    nfr, nfr_model, cnf, cnf_model, _ = nuisance(
                        replication,
                        fold,
                        sample_data,
                        outcomes,
                        split,
                        models / "original",
                        device,
                        original=False,
                    )
                    coefficients = []
                    densities = []
                    for dose in DOSES:
                        raw = sample_data[heldout].copy()
                        raw[:, -1] = dose
                        coefficients.append(
                            nfr_coefficients(nfr, nfr_model, raw, device)
                        )
                        densities.append(cnf_density(cnf, cnf_model, raw, device))
                    fold_predictions.append(
                        prepare_sensitivity_fold(
                            np.array(coefficients),
                            nfr["v"],
                            outcomes[heldout],
                            sample_data[heldout, -1],
                            np.array(densities),
                        )
                    )
                truth = np.zeros((3, len(evaluation)))
                mean_treatment = sample_data[:, -1].mean()
                for start in range(0, size, 128):
                    truth += (
                        conditional_reference(
                            sample_data[start : start + 128, :-1],
                            mean_treatment,
                            evaluation,
                            device=device,
                        ).sum(1)
                        / size
                    )
                bandwidths, curves, _ = bandwidth_sensitivity(
                    fold_predictions, sample_data[:, -1], evaluation, factors
                )
                errors = np.abs(curves - truth[None])
                result = dict(
                    MAE=errors[:, :, -9:].mean(-1),
                    IMAE=errors[:, :, :-9] @ integration_weights,
                    bandwidth=bandwidths,
                )
                np.savez_compressed(result_file, **result)
            main = int(np.flatnonzero(factors == 1)[0])
            for dose_index, dose in enumerate(DOSES):
                size_rows.append(
                    dict(
                        N=size,
                        rep=replication,
                        seed=921000 + replication,
                        dose=dose,
                        MAE=result["MAE"][main, dose_index],
                        IMAE=result["IMAE"][main, dose_index],
                    )
                )
                if size == 50000:
                    for factor_index, factor in enumerate(factors):
                        bandwidth_rows.append(
                            dict(
                                rep=replication,
                                seed=921000 + replication,
                                N=size,
                                dose=dose,
                                factor=factor,
                                MAE=result["MAE"][factor_index, dose_index],
                                IMAE=result["IMAE"][factor_index, dose_index],
                                bandwidth=result["bandwidth"][dose_index] * factor,
                            )
                        )
            print(
                f"Scored N={size}, replication {replication + 1}/{repetitions}",
                flush=True,
            )
    return (pd.DataFrame(size_rows), pd.DataFrame(bandwidth_rows))
