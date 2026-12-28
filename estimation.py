"Cross-fitted distributional effects, policy evaluation, and simulation workflows."

from pathlib import Path

import joblib
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.isotonic import isotonic_regression
import torch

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
    XGB_VERSION,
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
    xgb_gps,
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
    """Appendix F: pool out-of-fold NFR/CNF scores before integrating by dose."""
    n, m = outcomes.shape
    h0 = treatment.std() * n ** (-0.2)
    b, epsilon = 2 * h0, 0.5
    if not np.isfinite(h0) or h0 <= 0:
        raise ValueError("AMISE requires positive treatment variation")

    # The score is piecewise cubic on the common partition of both folds.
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
        # The regression term cancels in the two pilot Dist-APOs.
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
    if not (np.all(squared_bias > 0) and np.all(variance > 0)):
        raise ValueError("No interior AMISE minimum: check pilot scores and overlap")
    bandwidth = (variance / (4 * n * squared_bias)) ** 0.2
    if not np.all(np.isfinite(bandwidth) & (bandwidth > 0)):
        raise ValueError("Invalid AMISE bandwidth")
    return bandwidth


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


# Historical post hoc screening for Table 5. Each 50 x 6 grid was checked
# for positive mean regrets and Monte Carlo SEs at four decimal places.
# Round, attempt, linear origin, quadratic origin, passed on the original runs.
COST_GRID_SEARCH = (
    ("initial_grid", 1, 0.005, 0.010, True),
    ("zero_quadratic_origin", 1, 0.005, 0.000, False),
    ("zero_quadratic_origin", 2, 0.000, 0.000, False),
    ("zero_quadratic_origin", 3, 0.010, 0.000, False),
    ("zero_quadratic_origin", 4, 0.015, 0.000, True),
)


def cost_grid():
    """Use the final recorded grid without repeating the search on new estimates."""
    start1, start2 = COST_GRID_SEARCH[-1][2:4]
    c1 = start1 + 0.030 * np.arange(50)
    c2 = start2 + 0.500 * np.arange(6)
    return np.array([(linear, quadratic) for quadratic in c2 for linear in c1])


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


def nuisance(rep, fold, sample_data, outcomes, split, directory, device):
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
    ipw = np.zeros((len(GPS), 3, len(q)))
    dml = np.zeros((5, len(GPS), 3, len(q)))
    truth = np.zeros((3, len(q)))
    loss = np.zeros(5)
    gps_loss = np.zeros(len(GPS))
    (cache / "amise").mkdir(parents=True, exist_ok=True)
    terms = []
    empirical = np.zeros((3, m))
    cdf = np.zeros((3, 1401))
    predictions = []
    models = []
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
        # Cache XGB-GPS separately to reuse the five existing density fits.
        xgb_file = cache / "gps" / f"xgb-{XGB_VERSION}_r{rep:03d}_f{fold}.npz"
        if xgb_file.exists():
            with np.load(xgb_file) as f:
                boosted = f["density"]
        else:
            boosted, tuning = xgb_gps(
                sample_data, split, heldout, 17003 + fold + 1009 * rep
            )
            np.savez_compressed(xgb_file, density=boosted, **tuning)
        gps = np.concatenate((gps[:-1], boosted[None], gps[-1:]))
        coef = np.stack([nfr_coefficients(nfr, model, raw, device) for raw in evals])
        predictions.append((heldout, coef, gps[CNF]))
        models.append((split, statistical, gps))

    bandwidth = select_bandwidth(sample_data[:, -1], outcomes, predictions)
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
                sample_data[rows, :10], sample_data[:, -1].mean(), q, device=device
            )
            truth += ref.sum(1) / n
            for ai, a in enumerate(DOSES):
                raw = sample_data[rows].copy()
                raw[:, -1] = a
                coeff = nfr_coef[ai, start : start + len(rows)]
                mu = []
                for saved in statistical:
                    value = predict_statistical(saved, raw)
                    mu.append(
                        value[:, index]
                        if saved["response"] == "step"
                        else value @ space(saved["v"], m).evaluate(q).T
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
        file = cache / "amise" / f"cdf_r{rep:03d}_f{fold}.npz"
        contribution = None
        if file.exists():
            with np.load(file) as f:
                if np.array_equal(f["bandwidth"], bandwidth):
                    contribution = f["contribution"]
        if contribution is None:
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
                saved, feature_model, sample_data, outcomes, heldout, ww[CNF]
            )
            np.savez_compressed(file, contribution=contribution, bandwidth=bandwidth)
        cdf += contribution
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
    return dict(
        bandwidth=bandwidth,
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
    m = outcomes.shape[1]
    index = np.searchsorted(np.arange(1, m + 1) / m, q, side="left").clip(0, m - 1)
    predictions = []
    for fold, (split, heldout) in enumerate(folds(rep, n)):
        directory = cache / case
        directory.mkdir(exist_ok=True)
        file = directory / f"nfr_r{rep:03d}_f{fold}.pt"
        if not file.exists():
            torch.save(
                fit_nfr(sample_data, outcomes, split, 17003 + fold + 1009 * rep, device),
                file,
            )
        nfr = torch.load(file, map_location="cpu")
        model = load_nfr(nfr, device)
        with np.load(cache / "gps" / f"density_r{rep:03d}_f{fold}.npz") as saved:
            gps = saved["density"][-1]
        coefficients = []
        for a in DOSES:
            raw = sample_data[heldout].copy()
            raw[:, -1] = a
            coefficients.append(nfr_coefficients(nfr, model, raw, device))
        predictions.append((heldout, np.stack(coefficients), gps))

    bandwidth = select_bandwidth(sample_data[:, -1], outcomes, predictions)
    for heldout, coefficients, gps in predictions:
        ww = weights(sample_data[heldout, -1], gps, bandwidth)
        for ai, coeff in enumerate(coefficients):
            local = (coeff * (1 - ww[ai, :, None])).sum(0) / n
            estimate[ai] += (
                local @ space(coeff.shape[1], m).evaluate(q).T
                + (ww[ai] @ outcomes[heldout] / n)[index]
            )
    return estimate, bandwidth


def run(directory, cache, reps=100, device="cuda"):
    """Fit estimators and save replication-level errors for the manuscript outputs."""
    directory = Path(directory)
    cache = Path(cache)
    results = cache / "amise"
    results.mkdir(parents=True, exist_ok=True)
    cases = ("dispersion", "upper_tail", "lower_tail")
    for rep in range(reps):
        file = results / f"r{rep:03d}_xgb-{XGB_VERSION}.npz"
        if file.exists():
            continue
        print("Starting replication", rep + 1, "of", reps, flush=True)
        with np.load(directory / f"r{rep:03d}.npz") as saved:
            sample_data, u, base, noise = (
                saved[key] for key in ("sample_data", "u", "base", "noise")
            )
        result = fit_original(
            rep, sample_data, outcome(sample_data, u, base, noise), cache, device
        )
        previous = results / f"r{rep:03d}.npz"
        if previous.exists():
            with np.load(previous) as saved:
                for key in ("policy_truth", "grid_loss", "grid_bandwidth"):
                    result[key] = saved[key]
            np.savez_compressed(file, **result)
            continue
        result["policy_truth"] = policy_reference(sample_data, device)
        gridloss = np.empty((3, 4))
        grid_bandwidth = np.empty((len(cases), len(DOSES)))
        for ci, case in enumerate(cases):
            print("Evaluating", case, "for replication", rep + 1, flush=True)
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
            estimate, grid_bandwidth[ci] = fit_grid(
                rep,
                sample_data,
                outcome(sample_data, u, base, noise, case),
                case,
                cache,
                reference,
                device,
            )
            gridloss[ci, 3] = pooled_loss(
                estimate, reference["truth"], reference["weights"]
            )
        result["grid_loss"] = gridloss
        result["grid_bandwidth"] = grid_bandwidth
        np.savez_compressed(file, **result)
        print("Replication", rep + 1, "of", reps, flush=True)


def load_results(cache, reps, parameters):
    """Read results created by the local training run, without fitting any models."""
    results = []
    for rep in range(reps):
        file = Path(cache) / "amise" / f"r{rep:03d}_xgb-{XGB_VERSION}.npz"
        if not file.exists():
            raise FileNotFoundError(f"Missing {file}. Run replicate.py --mode run first.")
        with np.load(file) as saved:
            results.append(dict(saved))
    output = {key: np.stack([result[key] for result in results]) for key in results[0]}
    output["quantiles"], output["weights"] = quadrature()
    output["parameters"] = parameters
    return output
