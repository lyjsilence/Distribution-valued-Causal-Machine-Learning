"Outcome regression, generalized propensity estimation, and model selection."

from copy import deepcopy
from functools import lru_cache

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import lsq_linear, minimize
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import norm
from sklearn.linear_model import Lasso
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer
import torch
import xgboost as xgb

from data import DOSES
from models import CoefficientNet, Regressor, flow

BASES = (5, 9, 15, 25)
XGB_VERSION = xgb.__version__


class Space:
    """Cubic spline geometry for exact loss integration against empirical step quantiles."""

    def __init__(self, v, m=100):
        self.v = v
        self.knots = np.r_[np.zeros(3), np.linspace(0, 1, v - 2), np.ones(3)]
        self.spline = BSpline(self.knots, np.eye(v), 3, extrapolate=False)
        x, w = np.polynomial.legendre.leggauss(4)
        edges = np.unique(self.knots)
        q = np.concatenate(
            [(a + b) / 2 + (b - a) * x / 2 for a, b in zip(edges[:-1], edges[1:])]
        )
        weights = np.concatenate(
            [(b - a) * w / 2 for a, b in zip(edges[:-1], edges[1:])]
        )
        b = self.spline(q)
        self.G = b.T @ (weights[:, None] * b)
        self.L = cholesky(self.G, lower=True)
        self.W = solve_triangular(self.L.T, np.eye(v), lower=False)
        primitive = self.spline.antiderivative()
        self.H = np.diff(primitive(np.linspace(0, 1, m + 1)), axis=0)
        self.integral = self.H.sum(0)

    def evaluate(self, q):
        return self.spline(np.asarray(q))

    def monotone_initial(self, c):
        prefix = np.tril(np.ones((self.v, self.v)))
        target = solve_triangular(self.L, c, lower=True)
        lower = np.r_[-np.inf, np.full(self.v - 1, 1e-05)]
        result = lsq_linear(
            self.L.T @ prefix,
            target,
            bounds=(lower, np.full(self.v, np.inf)),
            tol=1e-12,
        )
        if not result.success:
            raise RuntimeError("Mean-curve monotone initialization failed")
        return prefix @ result.x


@lru_cache(None)
def space(v, m=100):
    return Space(v, m)


def design(sample_data, knots, transformer=None):
    if knots == 0:
        return (np.column_stack((np.ones(len(sample_data)), sample_data)), None)
    pairs = sample_data[:, :10:2] * sample_data[:, 1:10:2]
    v = np.column_stack((sample_data, pairs))
    if transformer is None:
        transformer = SplineTransformer(
            n_knots=knots, degree=3, include_bias=False, extrapolation="linear"
        ).fit(v)
    b = transformer.transform(v)
    if sample_data.shape[1] == 11:
        b = np.column_stack((b, b[:, : 10 * (knots + 1)] * sample_data[:, -1:]))
    return (np.column_stack((np.ones(len(sample_data)), sample_data, b)), transformer)


def feature_design(sample_data, kind, knots, transformer=None, keep=None):
    if kind == "SPLINE":
        return (*design(sample_data, knots, transformer), None)
    if kind in ("LFR", "AFR"):
        if knots == 0:
            return (
                np.column_stack((np.ones(len(sample_data)), sample_data)),
                None,
                None,
            )
        if transformer is None:
            transformer = SplineTransformer(
                n_knots=knots, degree=3, include_bias=False, extrapolation="linear"
            ).fit(sample_data)
        return (
            np.column_stack(
                (np.ones(len(sample_data)), transformer.transform(sample_data))
            ),
            transformer,
            None,
        )
    if transformer is None:
        transformer = SplineTransformer(
            n_knots=knots,
            degree=3,
            include_bias=True,
            knots="quantile",
            extrapolation="linear",
        ).fit(sample_data)
    raw = transformer.transform(sample_data)
    width = knots + 2
    if keep is None:
        keep = np.arange(raw.shape[1]) % width != 0
    return (
        np.column_stack((np.ones(len(sample_data)), raw[:, keep])),
        transformer,
        keep,
    )


def fit_statistical(name, sample_data, outcomes, split):
    """Select functional regression settings by validation, then fit the specified statistical estimator."""
    moments = {v: outcomes @ space(v, outcomes.shape[1]).H for v in BASES}
    constant = np.mean(outcomes * outcomes, axis=1)
    train_indices, validation_indices, training_indices = split
    if name == "GCV":
        best = None
        for knots in (5, 9):
            f, trans, keep = feature_design(sample_data[training_indices], name, knots)
            width = knots + 2
            diff = np.diff(np.eye(width), n=2, axis=0)[:, 1:]
            penalty = np.zeros((f.shape[1], f.shape[1]))
            penalty[1:, 1:] = np.kron(np.eye(11), diff.T @ diff)
            gram = f.T @ f
            rhs = f.T @ outcomes[training_indices]
            ysum = float(np.sum(outcomes[training_indices] ** 2))
            n = len(training_indices)
            for strength in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
                factor = cho_factor(
                    gram + strength * penalty + 1e-08 * np.eye(len(gram))
                )
                coef = cho_solve(factor, rhs)
                df = np.trace(cho_solve(factor, gram))
                loss = (
                    ysum - 2 * np.sum(coef * rhs) + np.sum(coef * (gram @ coef))
                ) / (n * outcomes.shape[1])
                gcv = loss / (1 - df / n) ** 2
                if best is None or gcv < best[0]:
                    best = (gcv, knots, strength, coef, trans, keep, df)
        value, knots, strength, coef, trans, keep, df = best
        v = outcomes.shape[1]
        response = "step"
        metadata = dict(
            knots=knots, penalty=strength, gcv=value, df=df, response_basis=100
        )
    else:
        configurations = (
            (0,) if name == "LFR" else (3, 5, 7) if name == "AFR" else (0, 3, 5)
        )
        strengths = (
            (0.1, 1.0, 20.0, 100.0) if name in ("LFR", "AFR") else (1.0, 20.0, 100.0)
        )
        best = None
        for knots in configurations:
            f, trans, _ = feature_design(sample_data[train_indices], name, knots)
            fv, _, _ = feature_design(
                sample_data[validation_indices], name, knots, trans
            )
            gram = f.T @ f
            vg = fv.T @ fv
            train_rhs = np.concatenate(
                [f.T @ moments[v][train_indices] @ space(v).W for v in BASES], axis=1
            )
            val_rhs = np.concatenate(
                [fv.T @ moments[v][validation_indices] @ space(v).W for v in BASES],
                axis=1,
            )
            penalty = np.eye(len(gram))
            if name != "SPLINE":
                penalty[0, 0] = 0
            for strength in strengths:
                solution = cho_solve(cho_factor(gram + strength * penalty), train_rhs)
                a = 0
                for v in BASES:
                    c = solution[:, a : a + v]
                    rhs = val_rhs[:, a : a + v]
                    a += v
                    loss = (
                        np.sum(c * (vg @ c))
                        - 2 * np.sum(c * rhs)
                        + constant[validation_indices].sum()
                    ) / len(validation_indices)
                    key = (loss, knots, v, strength)
                    if best is None or key < best:
                        best = key
        value, knots, v, strength = best
        f, trans, keep = feature_design(sample_data[training_indices], name, knots)
        penalty = np.eye(f.shape[1])
        if name != "SPLINE":
            penalty[0, 0] = 0
        coef = (
            cho_solve(
                cho_factor(f.T @ f + strength * penalty),
                f.T @ moments[v][training_indices] @ space(v).W,
            )
            @ space(v).W.T
        )
        response = "bspline"
        metadata = dict(
            knots=knots, basis=v, penalty=strength, validation_functional_loss=value
        )
    return dict(
        name=name,
        transformer=trans,
        keep=keep,
        knots=knots,
        coefficients=coef,
        response=response,
        v=v,
        metadata=metadata,
    )


def predict_statistical(saved, sample_data):
    features = feature_design(
        sample_data, saved["name"], saved["knots"], saved["transformer"], saved["keep"]
    )[0]
    return features @ saved["coefficients"]


def linear_gaussian(sample_data, training_indices, evals):
    x = sample_data[training_indices, :-1]
    center = x.mean(0)
    scale = x.std(0)

    def design(value):
        return np.column_stack((np.ones(len(value)), (value[:, :-1] - center) / scale))

    features = design(sample_data[training_indices])
    a = sample_data[training_indices, -1]
    coefficients = np.linalg.lstsq(features, a, rcond=None)[0]
    sd = np.sqrt(np.mean((a - features @ coefficients) ** 2))
    prediction = np.array(
        [
            norm.pdf((value[:, -1] - design(value) @ coefficients) / sd) / sd
            for value in evals
        ]
    )
    return (prediction, dict(params=len(coefficients) + 1))


def multi_gps(sample_data, split, evals):
    train_indices, validation_indices, training_indices = split

    def prepare(idx):
        poly = PolynomialFeatures(2, include_bias=False)
        f = poly.fit_transform(sample_data[idx, :-1] - sample_data[idx, :-1].mean(0))
        m = f.mean(0)
        sd = f.std(0).clip(0.01)
        return (
            (f - m) / sd,
            lambda x: (poly.transform(x - sample_data[idx, :-1].mean(0)) - m) / sd,
        )

    x, transform = prepare(train_indices)
    v = transform(sample_data[validation_indices, :-1])
    best = (np.inf,)

    def target(a, h):
        return norm.pdf((a[:, None] - DOSES) / h) / h

    scale = sample_data[train_indices, -1].std()
    gold = target(sample_data[validation_indices, -1], 0.2 * scale)

    def fit(xx, yy, pen, vv):
        return np.column_stack(
            [
                Lasso(alpha=pen, max_iter=3000, tol=1e-06).fit(xx, j).predict(vv)
                for j in yy.T
            ]
        )

    for ha in (0.16, 0.28, 0.48):
        yy = target(sample_data[train_indices, -1], ha * scale)
        for pen in (0.002, 0.008, 0.025):
            best = min(best, (np.mean((fit(x, yy, pen, v) - gold) ** 2), ha, pen))
    loss, ha, pen = best
    x, f = prepare(training_indices)
    yy = target(
        sample_data[training_indices, -1], ha * sample_data[training_indices, -1].std()
    )
    return (fit(x, yy, pen, f(evals[0][:, :-1])).T, dict(val=loss, ha=ha, penalty=pen))


def xgb_gps(sample_data, split, heldout, seed):
    """Fit one boosted kernel-response regression per dose within the outer fold."""
    train, validation, full = split
    x, a = sample_data[:, :-1], sample_data[:, -1]
    scale = a[train].std()

    def target(rows, h):
        z = (a[rows, None] - DOSES) / h
        return np.exp(-0.5 * z**2) / (np.sqrt(2 * np.pi) * h)

    params = dict(
        objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
        max_bin=128, eta=0.06, min_child_weight=25, reg_lambda=1, nthread=1, seed=seed,
    )
    dtrain, dval, dfull, dtest = [
        xgb.DMatrix(x[rows], nthread=1) for rows in (train, validation, full, heldout)
    ]
    validation_target = target(validation, 0.2 * scale)
    candidates = []
    for ratio in (0.16, 0.28, 0.48):
        response = target(train, ratio * scale)
        for depth in (2, 4):
            losses, rounds = [], []
            for j in range(len(DOSES)):
                dtrain.set_label(response[:, j])
                dval.set_label(validation_target[:, j])
                model = xgb.train(
                    dict(params, max_depth=depth), dtrain, 500,
                    evals=[(dval, "validation")], early_stopping_rounds=30,
                    verbose_eval=False,
                )
                rounds.append(model.best_iteration + 1)
                losses.append(model.best_score**2)
            candidates.append((np.mean(losses), ratio, depth, rounds))

    loss, ratio, depth, rounds = min(candidates)
    response = target(full, ratio * a[full].std())
    predictions = []
    for j, count in enumerate(rounds):
        dfull.set_label(response[:, j])
        model = xgb.train(dict(params, max_depth=depth), dfull, count)
        predictions.append(model.predict(dtest))
    return np.array(predictions, dtype=float), dict(
        validation_mse=loss, bandwidth_ratio=ratio, max_depth=depth, rounds=rounds
    )


def kernel_density(sample_data, indices, evals):
    train_indices, validation_indices, training_indices = indices
    x = sample_data[train_indices, :-1]
    center = x.mean(0)
    scale = x.std(0)
    xs = (x - center) / scale
    vv = (sample_data[validation_indices, :-1] - center) / scale
    a = sample_data[train_indices, -1]
    ac = (a - a.mean()) / a.std()
    strength = np.maximum(abs(xs.T @ ac), abs(xs.T @ (ac**2 - 1)))
    columns = [np.argsort(strength)[-top:] for top in (2, 5, 10)]
    hxs = (0.35, 0.7, 1.4, 2.8)
    has = np.array([0.16, 0.28, 0.48]) * a.std()
    loss = np.zeros((3, 4, 3))
    for start in range(0, len(validation_indices), 256):
        stop = min(start + 256, len(validation_indices))
        residual = sample_data[validation_indices[start:stop], -1, None] - a
        kernels = np.exp(-0.5 * (residual[None] / has[:, None, None]) ** 2) / (
            np.sqrt(2 * np.pi) * has[:, None, None]
        )
        for k, cols in enumerate(columns):
            dist = cdist(vv[start:stop, cols], xs[:, cols], "sqeuclidean")
            dist -= dist.min(1, keepdims=True)
            for j, hx in enumerate(hxs):
                weight = np.exp(-dist / (2 * hx**2))
                weight /= weight.sum(1, keepdims=True)
                dens = np.einsum("in,kin->ki", weight, kernels, optimize=False)
                loss[k, j] += -np.log(dens.clip(1e-300)).sum(1)
    trials = [
        (loss[k, j, l] / len(validation_indices), top, hx, ha)
        for k, top in enumerate((2, 5, 10))
        for j, hx in enumerate(hxs)
        for l, ha in enumerate((0.16, 0.28, 0.48))
    ]
    value, top, hx, ha = min(trials)
    x = sample_data[training_indices, :-1]
    center = x.mean(0)
    scale = x.std(0)
    xs = (x - center) / scale
    a = sample_data[training_indices, -1]
    ac = (a - a.mean()) / a.std()
    strength = np.maximum(abs(xs.T @ ac), abs(xs.T @ (ac**2 - 1)))
    cols = np.argsort(strength)[-top:]
    xs = xs[:, cols]
    width = ha * a.std()
    kernels = norm.pdf((DOSES[:, None] - a) / width) / width
    pred = []
    for start in range(0, len(evals[0]), 256):
        vv = (evals[0][start : start + 256, cols] - center[cols]) / scale[cols]
        dist = cdist(vv, xs, "sqeuclidean")
        dist -= dist.min(1, keepdims=True)
        weight = np.exp(-dist / (2 * hx**2))
        weight /= weight.sum(1, keepdims=True)
        pred.append(kernels @ weight.T)
    return (
        np.concatenate(pred, axis=1),
        dict(val=float(value), conditioning_dimensions=int(top), hx=hx, ha=width),
    )


def spline_gaussian(sample_data, split, evals):
    train_indices, validation_indices, training_indices = split

    def fit(indices, knots, penalty):
        f, transformer = design(sample_data[indices, :10], knots)
        k = f.shape[1]

        def objective(par):
            mu, eta = (f @ par[:k], f @ par[k:])
            sd = np.logaddexp(0, eta) + 0.001
            resid = (mu - sample_data[indices, -1]) / sd
            value = np.mean(np.log(sd) + 0.5 * resid**2) + 0.5 * penalty * (
                par @ par
            ) / len(indices)
            gradient = np.r_[
                f.T @ (resid / sd), f.T @ ((1 - resid**2) * expit(eta) / sd)
            ]
            return (value, (gradient + penalty * par) / len(indices))

        result = minimize(
            objective,
            np.zeros(2 * k),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=180, ftol=1e-08),
        )
        if not result.success:
            result = minimize(
                objective,
                result.x,
                jac=True,
                method="L-BFGS-B",
                options=dict(maxiter=3000, ftol=1e-09),
            )

        def predict(raw):
            features = design(raw[:, :10], knots, transformer)[0]
            sd = np.logaddexp(0, features @ result.x[k:]) + 0.001
            return norm.pdf((raw[:, -1] - features @ result.x[:k]) / sd) / sd

        return predict

    trials = []
    for knots in (0, 3, 5):
        for penalty in (1.0, 20.0, 100.0):
            prediction = fit(train_indices, knots, penalty)(
                sample_data[validation_indices]
            )
            trials.append((-np.log(prediction.clip(1e-300)).mean(), knots, penalty))
    loss, knots, penalty = min(trials)
    predict = fit(training_indices, knots, penalty)
    return (
        np.array([predict(raw) for raw in evals]),
        dict(knots=knots, penalty=penalty),
    )


def fit_gps(sample_data, split, evals):
    return np.stack(
        (
            linear_gaussian(sample_data, split[2], evals)[0],
            spline_gaussian(sample_data, split, evals)[0],
            kernel_density(sample_data, split, evals)[0],
            multi_gps(sample_data, split, evals)[0],
        )
    )


def predict(model, sample_data, device):
    model.eval()
    with torch.no_grad():
        return (
            torch.cat(
                [
                    model(torch.tensor(x, dtype=torch.float32, device=device))
                    for x in np.array_split(
                        sample_data, max(1, len(sample_data) // 1024)
                    )
                ]
            )
            .cpu()
            .numpy()
        )


def fit_nfr(sample_data, outcomes, split, seed, device="cuda", epochs=240):
    """Retain the NFR checkpoint with the smallest integrated validation loss."""
    use_cuda = str(device).startswith("cuda")
    train_indices, validation_indices, training_indices = split
    center = sample_data[train_indices].mean(0)
    scale = sample_data[train_indices].std(0).clip(0.01)
    location = float(outcomes[train_indices].mean())
    yscale = max(float(outcomes[train_indices].std()), 0.01)
    x = torch.tensor((sample_data - center) / scale, dtype=torch.float32, device=device)
    means = outcomes.mean(1)
    constant = np.mean(outcomes * outcomes, axis=1)
    best = None
    for v in BASES:
        s = space(v, outcomes.shape[1])
        c = (outcomes @ s.H - location * s.integral) / yscale
        target = c @ s.W
        residual = (
            constant - 2 * location * means + location**2
        ) / yscale**2 - np.sum(target * target, axis=1)
        initial = s.monotone_initial(c[train_indices].mean(0))
        tt = torch.tensor(target, dtype=torch.float32, device=device)
        rr = torch.tensor(residual.clip(0), dtype=torch.float32, device=device)
        chol = torch.tensor(s.L, dtype=torch.float32, device=device)
        for rate in (0.003, 0.001):
            torch.manual_seed(seed)
            model = CoefficientNet(v, initial).to(device)
            optimizer = torch.optim.Adam(
                model.parameters(), lr=rate, weight_decay=0.001,
                fused=use_cuda, capturable=use_cuda,
            )
            generator = torch.Generator(device=device).manual_seed(seed + 900)
            best_loss = np.inf
            substantive = np.inf
            last = 0
            for epoch in range(1, epochs + 1):
                for group in optimizer.param_groups:
                    group["lr"] = max(rate * 0.1, rate * 0.5 ** ((epoch - 1) // 32))
                model.train()
                order = torch.randperm(
                    len(train_indices), device=device, generator=generator
                )
                for ids in order.split(128):
                    idx = train_indices[ids.cpu().numpy()]
                    optimizer.zero_grad()
                    loss = (
                        (model(x[idx]) @ chol - tt[idx]).square().sum(1) + rr[idx]
                    ).mean()
                    loss.backward()
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    loss = sum(
                        (
                            float(
                                (
                                    (model(x[idx]) @ chol - tt[idx]).square().sum(1)
                                    + rr[idx]
                                ).sum()
                            )
                            for idx in np.array_split(
                                validation_indices,
                                max(1, len(validation_indices) // 512),
                            )
                        )
                    ) / len(validation_indices)
                if loss < best_loss:
                    best_loss = loss
                    state = deepcopy(model.state_dict())
                if loss < substantive - 0.001:
                    substantive = loss
                    last = epoch
                if epoch >= 40 and epoch - last >= 22:
                    break
            key = (best_loss, v, -rate)
            if best is None or key < best[0]:
                best = (
                    key,
                    dict(
                        state=state,
                        v=v,
                        center=center,
                        scale=scale,
                        location=location,
                        yscale=yscale,
                        rate=rate,
                    ),
                )
    return best[1]


def load_nfr(saved, device="cpu"):
    model = CoefficientNet(saved["v"]).to(device)
    model.load_state_dict(saved["state"])
    return model.eval()


def nfr_coefficients(saved, model, sample_data, device):
    return (
        predict(model, (sample_data - saved["center"]) / saved["scale"], device)
        * saved["yscale"]
        + saved["location"]
    ).astype(float)


def fit_cnf(sample_data, split, seed, device="cuda", epochs=240):
    """Select the epoch count by inner validation, then refit on the outer training fold."""
    use_cuda = str(device).startswith("cuda")
    train_indices, validation_indices, training_indices = split
    center = sample_data[train_indices].mean(0)
    scale = sample_data[train_indices].std(0).clip(0.01)
    center[-1] = 0
    scale[-1] = 1
    x = torch.tensor((sample_data - center) / scale, dtype=torch.float32, device=device)
    validation_batches = np.array_split(
        validation_indices, max(1, len(validation_indices) // 512)
    )

    def optimize(indices, limit, select=False):
        torch.manual_seed(seed)
        model = flow().to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=0.003, weight_decay=0.001,
            fused=use_cuda, capturable=use_cuda,
        )
        generator = torch.Generator(device=device).manual_seed(seed + 900)
        best = np.inf
        substantive = np.inf
        last = 0
        best_epoch = 0
        for epoch in range(1, limit + 1):
            for group in optimizer.param_groups:
                group["lr"] = max(0.0003, 0.003 * 0.5 ** ((epoch - 1) // 32))
            model.train()
            order = torch.randperm(len(indices), device=device, generator=generator)
            for ids in order.split(128):
                optimizer.zero_grad()
                lp, penalty = model(x[indices[ids.cpu().numpy()]], steps=4)
                loss = -lp.mean() + 0.02 * penalty
                loss.backward()
                optimizer.step()
            if select:
                model.eval()
                with torch.no_grad():
                    loss = sum(
                        float(-model(x[i], steps=4)[0].sum())
                        for i in validation_batches
                    ) / len(validation_indices)
                if not np.isfinite(loss):
                    raise FloatingPointError("Nonfinite CNF validation loss")
                if loss < best:
                    best = loss
                    best_epoch = epoch
                if loss < substantive - 0.002:
                    substantive = loss
                    last = epoch
                if epoch >= 72 and epoch - last >= 32:
                    break
        return model, best_epoch, best

    _, best_epoch, best = optimize(train_indices, epochs, True)
    if best_epoch == 0:
        raise ValueError("CNF requires at least one training epoch")
    model, _, _ = optimize(training_indices, best_epoch)
    return dict(
        state={key: value.detach().cpu() for key, value in model.state_dict().items()},
        center=center,
        scale=scale,
        steps=4,
        width=32,
        best_epoch=best_epoch,
        validation_nll=best,
        training_rule="outer_refit",
    )


def load_cnf(saved, device="cpu"):
    model = flow(saved["width"]).to(device)
    model.load_state_dict(saved["state"])
    return model.eval()


def cnf_density(saved, model, sample_data, device="cpu"):
    x = (sample_data - saved["center"]) / saved["scale"]
    with torch.no_grad():
        value = torch.cat(
            [
                model(torch.tensor(b, dtype=torch.float32, device=device), steps=4)[0]
                for b in np.array_split(x, max(1, len(x) // 1024))
            ]
        )
    return np.exp(value.cpu().numpy()[:, 0]).astype(float)


def fit_features(sample_data, outcomes, split, seed, device="cuda", epochs=240):
    """Train the auxiliary feature network used by the causal CDF regression."""
    use_cuda = str(device).startswith("cuda")
    train_indices, validation_indices, training_indices = split
    q = outcomes[:, np.arange(10, 100, 10) - 1]
    center = sample_data[train_indices].mean(0)
    scale = sample_data[train_indices].std(0).clip(0.01)
    mean = q[train_indices].mean(0)
    sd = max(float(q[train_indices].std()), 0.01)
    x = torch.tensor((sample_data - center) / scale, dtype=torch.float32, device=device)
    target = torch.tensor((q - mean) / sd, dtype=torch.float32, device=device)

    def optimize(indices, select, limit):
        torch.manual_seed(seed)
        model = Regressor(q.shape[1]).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=0.003, weight_decay=0.001,
            fused=use_cuda, capturable=use_cuda,
        )
        generator = torch.Generator(device=device).manual_seed(seed + 900)
        best = np.inf
        substantive = np.inf
        last = 0
        best_epoch = 1
        for epoch in range(1, limit + 1):
            for group in optimizer.param_groups:
                group["lr"] = max(0.0003, 0.003 * 0.5 ** ((epoch - 1) // 32))
            model.train()
            order = torch.randperm(len(indices), device=device, generator=generator)
            for ids in order.split(128):
                idx = indices[ids.cpu().numpy()]
                optimizer.zero_grad()
                loss = (model(x[idx]) - target[idx]).square().mean()
                loss.backward()
                optimizer.step()
            if select:
                model.eval()
                with torch.no_grad():
                    loss = float(
                        (model(x[validation_indices]) - target[validation_indices])
                        .square()
                        .mean()
                    )
                if loss < best:
                    best = loss
                    best_epoch = epoch
                if loss < substantive - 0.001:
                    substantive = loss
                    last = epoch
                if epoch >= 40 and epoch - last >= 22:
                    break
        return (model, best_epoch)

    _, best_epoch = optimize(train_indices, True, epochs)
    model, _ = optimize(training_indices, False, best_epoch)
    return dict(
        parameters={k: v[:, None].detach().cpu() for k, v in model.named_parameters()},
        center=center,
        scale=scale,
    )


def hidden_features(saved, raw):
    parameters = {k: v[:, 0].detach() for k, v in saved["parameters"].items()}
    x = torch.tensor((raw - saved["center"]) / saved["scale"], dtype=torch.float32)
    groups = parameters["weight.0"].shape[0]
    with torch.no_grad():
        value = x.unsqueeze(0).expand(groups, -1, -1)
        for layer in (0, 1):
            value = torch.baddbmm(
                parameters[f"bias.{layer}"], value, parameters[f"weight.{layer}"]
            )
            centered = value - value.mean(-1, keepdim=True)
            value = (
                value
                + parameters[f"scale.{layer}"]
                * centered
                / (value.std(-1, keepdim=True) + 1e-06)
                + parameters[f"shift.{layer}"]
            )
            value = value.relu()
    return value.transpose(0, 1).reshape(len(raw), -1).numpy().astype(float)
