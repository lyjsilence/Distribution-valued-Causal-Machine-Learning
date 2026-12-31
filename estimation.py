from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.isotonic import isotonic_regression
import xgboost as xgb

from data import (
    CONTRASTS,
    DOSES,
    GRIDS,
    cdf_scores,
    conditional_reference,
    density,
    folds,
    grid_reference,
    outcome,
    policy_reference,
    quadrature,
    reconstruct,
)
from training import (
    batches,
    design,
    fit_cnf,
    fit_features,
    fit_gps,
    fit_nfr,
    fit_statistical,
    predict_statistical,
    space,
)

GPS = ("Linear Gaussian", "Spline Gaussian", "CKDE", "CL-MultiGPS", "XGB-GPS", "CNF")
CNF = GPS.index("CNF")


def kernel(h, a, observed):
    value = (observed - a) / h
    return 0.75 * np.maximum(0, 1 - value**2) / h


def weights(observed, density, bandwidth):
    k = kernel(np.asarray(bandwidth)[..., None], DOSES[:, None], observed)
    return k / np.maximum(density, 0.01)


def select_bandwidth(treatment, outcomes, predictions):
    n, m = outcomes.shape
    h0 = treatment.std() * n ** (-0.2)
    b, epsilon = 2 * h0, 0.5

    steps = np.arange(m + 1) / m
    knots = [space(coef.shape[-1], m).knots for _, coef, _ in predictions]
    edges = np.unique(np.concatenate([steps] + knots))
    x, w = np.polynomial.legendre.leggauss(4)
    half = np.diff(edges)[:, None] / 2
    q = (edges[:-1, None] + half * (1 + x)).ravel()
    integration = (half * w).ravel()
    index = np.searchsorted(steps[1:], q, side="left")

    bias = np.zeros((len(DOSES), len(q)))
    mean = np.zeros_like(bias)
    second = np.zeros_like(bias)
    for heldout, coef, gps in predictions:
        basis = space(coef.shape[-1], m).evaluate(q)
        observed = treatment[heldout]
        pilot = weights(observed, gps, h0)
        delta = weights(observed, gps, b)
        delta -= weights(observed, gps, epsilon * b)
        delta /= b**2 * (1 - epsilon**2)
        for start in range(0, len(heldout), 512):
            block = slice(start, start + 512)
            y = outcomes[heldout[block]][:, index]
            for j in range(len(DOSES)):
                mu = coef[j, block] @ basis.T
                residual = y - mu
                bias[j] += delta[j, block] @ residual
                score = mu + pilot[j, block, None] * residual
                mean[j] += score.sum(0)
                second[j] += np.einsum("ij,ij->j", score, score)

    squared_bias = (bias / n) ** 2 @ integration
    variance = h0 * ((second / n - (mean / n) ** 2) @ integration)
    return (variance / (4 * n * squared_bias)) ** 0.2


def functional_scores(coefficients, empirical):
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
        [feature_model(part) for part in batches(sample_data[training_indices], 1024)]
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
        for ai, raw in enumerate(intervention_samples(sample_data, rows)):
            features = design(raw, 5, saved["transform"])[0]
            features = (
                np.column_stack((features, feature_model(raw))) - saved["center"]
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
    return np.stack([cdf_scores(row, grid) for row in project_cdf(raw)], axis=1)


def cost_grid():
    c1 = 0.015 + 0.030 * np.arange(50)
    c2 = 0.500 * np.arange(6)
    return np.array([(linear, quadratic) for quadratic in c2 for linear in c1])


def policies(scores, parameters):
    t = DOSES + 0.5
    costs = parameters[:, :1] * t + parameters[:, 1:] * t * t
    values = scores[..., None, :] - costs
    tolerance = (
        1e-10 * np.maximum(1, np.max(abs(scores), axis=(-2, -1)))[..., None, None, None]
    )
    return np.argmax(values >= values.max(-1, keepdims=True) - tolerance, axis=-1)


def policy_regret(estimates, truth, parameters):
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
    return result


def pooled_loss(estimate, truth, w):
    error = np.stack(
        [
            estimate[..., a, :] - estimate[..., b, :] - (truth[a] - truth[b])
            for a, b in CONTRASTS
        ],
        axis=-2,
    )
    return (error**2 @ w).mean(-1)


def fold_seed(rep, fold):
    return 17003 + fold + 1009 * rep


def intervention_samples(sample_data, heldout):
    for a in DOSES:
        raw = sample_data[heldout].copy()
        raw[:, -1] = a
        yield raw


def fit_original(rep, sample_data, outcomes, device):
    q, w = quadrature()
    n, m = outcomes.shape
    index = np.searchsorted(np.arange(1, m + 1) / m, q, side="left").clip(0, m - 1)
    dr = np.zeros((5, 3, len(q)))
    ipw = np.zeros((len(GPS), 3, len(q)))
    dml = np.zeros((5, len(GPS), 3, len(q)))
    truth = np.zeros((3, len(q)))
    loss = np.zeros(5)
    gps_loss = np.zeros(len(GPS))
    terms = []
    empirical = np.zeros((3, m))
    cdf = np.zeros((3, 1401))
    predictions = []
    models = []
    for fold, (split, heldout) in enumerate(folds(rep, n)):
        seed = fold_seed(rep, fold)
        evals = list(intervention_samples(sample_data, heldout))
        nfr = fit_nfr(sample_data, outcomes, split, seed, device)
        cnf = fit_cnf(sample_data, split, seed, device)
        statistical = [
            fit_statistical(name, sample_data, outcomes, split)
            for name in ("LFR", "AFR", "SPLINE", "GCV")
        ]
        gps = fit_gps(
            sample_data,
            split,
            evals,
            heldout,
            seed,
            np.stack([cnf(raw) for raw in evals]),
        )
        coef = np.stack([nfr(raw) for raw in evals])
        predictions.append((heldout, coef, gps[CNF]))
        models.append((split, statistical, gps))

    bandwidth = select_bandwidth(sample_data[:, -1], outcomes, predictions)
    mean_a = sample_data[:, -1].mean()
    for fold, (heldout, nfr_coef, _) in enumerate(predictions):
        split, statistical, gps = models[fold]
        v = nfr_coef.shape[-1]
        ww = weights(sample_data[heldout, -1], gps, bandwidth)
        exact = np.array(
            [
                density(sample_data[heldout, :10], np.full(len(heldout), a))
                for a in DOSES
            ]
        )
        gps_loss += np.sum((gps - exact) ** 2, axis=(1, 2)) / (3 * n)
        coefficients = np.zeros((3, v))
        for start in range(0, len(heldout), 64):
            rows = heldout[start : start + 64]
            ref = conditional_reference(
                sample_data[rows, :10], mean_a, q, device=device
            )
            truth += ref.sum(1) / n
            for ai, raw in enumerate(intervention_samples(sample_data, rows)):
                coeff = nfr_coef[ai, start : start + len(rows)]
                mu = []
                for saved in statistical:
                    value = predict_statistical(saved, raw)
                    mu.append(
                        value[:, index]
                        if saved["name"] == "GCV"
                        else value @ space(value.shape[1], m).evaluate(q).T
                    )
                mu = np.array(mu + [coeff @ space(v, m).evaluate(q).T])
                loss += np.sum((mu - ref[ai]) ** 2 @ w, axis=1) / (3 * n)
                local = ww[:, ai, start : start + len(rows)]
                observed = outcomes[rows][:, index]
                dr[:, ai] += mu.sum(1) / n
                ipw[:, ai] += local @ observed / n
                dml[:, :, ai] += (
                    mu.sum(1)[:, None, :] / n
                    + np.einsum("gn,onq->ogq", local, observed[None] - mu) / n
                )
                coefficients[ai] += (coeff * (1 - local[CNF, :, None])).sum(0) / n
        terms.append((v, coefficients))
        empirical += ww[CNF] @ outcomes[heldout] / n
        feature_model = fit_features(
            sample_data, outcomes, split, fold_seed(rep, fold), device
        )
        saved = fit_cdf(sample_data, outcomes, split[2], feature_model)
        cdf += cdf_contribution(
            saved, feature_model, sample_data, outcomes, heldout, ww[CNF]
        )
    framework = np.stack(
        [
            np.stack((dr[o], ipw[g], dml[o, g]))
            for o, g in ((4, CNF), (4, 0), (0, CNF), (0, 0))
        ]
    )
    scores = np.stack(
        (
            functional_scores(terms, empirical),
            population_scores(cdf, np.linspace(-6, 8, 1401)),
        ),
        axis=1,
    )
    result = dict(
        outcome_loss=loss,
        gps_loss=np.sqrt(gps_loss),
        crossed_loss=pooled_loss(dml, truth, w),
        framework_loss=pooled_loss(framework, truth, w),
        figure=framework[0, :, 2] - framework[0, :, 0],
        figure_truth=truth[2] - truth[0],
        policy_estimates=scores,
    )

    return result, [gps for _, _, gps in predictions]


def fit_grid(rep, sample_data, outcomes, fold_gps, q, device):
    estimate = np.zeros((3, len(q)))
    n, m = outcomes.shape
    index = np.searchsorted(np.arange(1, m + 1) / m, q, side="left").clip(0, m - 1)
    predictions = []
    for fold, (split, heldout) in enumerate(folds(rep, n)):
        nfr = fit_nfr(sample_data, outcomes, split, fold_seed(rep, fold), device)
        coef = np.stack(
            [nfr(raw) for raw in intervention_samples(sample_data, heldout)]
        )
        predictions.append((heldout, coef, fold_gps[fold]))

    bandwidth = select_bandwidth(sample_data[:, -1], outcomes, predictions)
    for heldout, coefficients, gps in predictions:
        ww = weights(sample_data[heldout, -1], gps, bandwidth)
        for ai, coeff in enumerate(coefficients):
            local = (coeff * (1 - ww[ai, :, None])).sum(0) / n
            estimate[ai] += (
                local @ space(coeff.shape[1], m).evaluate(q).T
                + (ww[ai] @ outcomes[heldout] / n)[index]
            )
    return estimate


def result_file(cache, rep):
    return Path(cache) / "amise" / f"r{rep:03d}_xgb-{xgb.__version__}.npz"


def run(directory, cache, reps=100, device="cuda"):
    (cache / "amise").mkdir(parents=True, exist_ok=True)
    cases = ("dispersion", "upper_tail", "lower_tail")
    for rep in range(reps):
        with np.load(directory / f"r{rep:03d}.npz") as saved:
            sample_data, u, base, noise = (
                saved[key] for key in ("sample_data", "u", "base", "noise")
            )
        result, fold_gps = fit_original(
            rep, sample_data, outcome(sample_data, u, base, noise), device
        )
        result["policy_truth"] = policy_reference(sample_data, device)
        gridloss = np.empty((3, 4))
        for ci, case in enumerate(cases):
            reference = grid_reference(sample_data, case, device)
            for method, knots in enumerate(GRIDS):
                reconstructed = reconstruct(
                    reference["points"][:, method],
                    knots,
                    reference["means"],
                    reference["quantiles"],
                )
                gridloss[ci, method] = pooled_loss(
                    reconstructed, reference["truth"], reference["weights"]
                )
            estimate = fit_grid(
                rep,
                sample_data,
                outcome(sample_data, u, base, noise, case),
                fold_gps,
                reference["quantiles"],
                device,
            )
            gridloss[ci, 3] = pooled_loss(
                estimate, reference["truth"], reference["weights"]
            )
        result["grid_loss"] = gridloss
        np.savez_compressed(result_file(cache, rep), **result)


def load_results(cache, reps):
    results = []
    for rep in range(reps):
        with np.load(result_file(cache, rep)) as saved:
            results.append(dict(saved))
    output = {key: np.stack([result[key] for result in results]) for key in results[0]}
    output["quantiles"] = quadrature()[0]
    output["parameters"] = cost_grid()
    return output
