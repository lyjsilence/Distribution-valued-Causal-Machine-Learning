"Synthetic samples, treatment assignment, and noise-convolved oracle functions."

from functools import lru_cache

import numpy as np
from scipy.special import ndtr
from scipy.stats import beta, norm
from sklearn.model_selection import KFold
import torch

DOSES = np.array([-0.5, 0.0, 0.5])

MEANS = np.repeat(np.arange(-2, 3), 2)

CONTRASTS = ((1, 0), (2, 0), (2, 1))

GRIDS = (
    np.array([0.5, 0.75, 0.9, 0.95, 0.99]),
    np.array([0.01, 0.05, 0.1, 0.25, 0.5]),
    np.array([0.1, 0.3, 0.5, 0.7, 0.9]),
)


@lru_cache(None)
def beta_table():
    u = np.linspace(0, 1, 16385)
    return np.array([beta.ppf(u, k / 10, k / 10) for k in range(1, 6)])


def outcome_weights(x):
    value = np.exp(x[:, ::2] * x[:, 1::2])
    return value / value.sum(1, keepdims=True)


def mixture_quantile(weights, u):
    table = beta_table()
    if u.ndim == 1:
        return weights @ np.array(
            [np.interp(u, np.linspace(0, 1, len(b)), b) for b in table]
        )
    pos = u * 16384
    index = np.minimum(pos.astype(int), 16383)
    fraction = pos - index
    return sum(
        (
            weights[:, j, None] * (b[index] + fraction * (b[index + 1] - b[index]))
            for j, b in enumerate(table)
        )
    )


def interaction(x):
    sample_data = x - MEANS
    return (sample_data[:, ::2] * sample_data[:, 1::2]).sum(1) / np.sqrt(5)


def perturbation(case, u):
    if case == "dispersion":
        return np.sqrt(3) * (2 * u - 1)
    if case == "upper_tail":
        return np.sqrt(12) * np.maximum(u - 0.75, 0) / 0.25
    return -np.sqrt(12) * np.maximum(0.25 - u, 0) / 0.25


def sample(rep, n=50000, m=100):
    """Generate one replication using independent streams for covariates, treatment, outcomes, and noise."""
    streams = [
        np.random.default_rng(s) for s in np.random.SeedSequence(921000 + rep).spawn(5)
    ]
    x = streams[0].normal(size=(n, 10)) + MEANS
    innovation = streams[1].normal(size=n)
    component = streams[2].random(n) < 0.2
    a = 0.1 * x.sum(1) + np.logaddexp(0, 0.05 * x.sum(1)) * (
        np.sqrt(7 / 16) * innovation + np.where(component, 1.5, -0.375)
    )
    u = streams[3].uniform(size=(n, m))
    noise = streams[4].normal(0, 0.05, size=(n, m))
    return (np.column_stack((x, a)), u, mixture_quantile(outcome_weights(x), u), noise)


def inputs(rep, n=50000):
    """Regenerate covariates and assigned treatments without generating repeated outcomes."""
    streams = [
        np.random.default_rng(s) for s in np.random.SeedSequence(921000 + rep).spawn(5)
    ]
    x = streams[0].normal(size=(n, 10)) + MEANS
    innovation = streams[1].normal(size=n)
    component = streams[2].random(n) < 0.2
    a = 0.1 * x.sum(1) + np.logaddexp(0, 0.05 * x.sum(1)) * (
        np.sqrt(7 / 16) * innovation + np.where(component, 1.5, -0.375)
    )
    return np.column_stack((x, a))


def outcome(sample_data, u, base, noise, case="original"):
    """Construct sorted individual outcomes under the requested DGP."""
    a = sample_data[:, -1]
    outcomes = (
        (a.mean() + np.exp(a))[:, None] * base
        if case == "original"
        else base + np.logaddexp(0, a)[:, None] * perturbation(case, u)
    )
    return np.sort(
        outcomes
        + 0.15 * a[:, None] * interaction(sample_data[:, :-1])[:, None]
        + noise,
        axis=1,
    )


def folds(rep, n=50000):
    """Return individual-level outer folds and their inner training/validation split."""
    seed = 921000 + rep
    for fold, (training_indices, heldout) in enumerate(
        KFold(2, shuffle=True, random_state=seed + 3000).split(np.arange(n))
    ):
        order = np.random.default_rng(seed + 5000 + fold).permutation(training_indices)
        yield ((order[n // 10 :], order[: n // 10], training_indices), heldout)


def density(x, a):
    mean = 0.1 * x.sum(1)
    sd = np.logaddexp(0, 0.05 * x.sum(1))
    width = np.sqrt(7 / 16) * sd
    return (
        0.8 * norm.pdf((a - mean + 0.375 * sd) / width)
        + 0.2 * norm.pdf((a - mean - 1.5 * sd) / width)
    ) / width


def quadrature(order=8):
    x, w = np.polynomial.legendre.leggauss(order)
    tail = np.array([1e-06, 1e-05, 0.0001, 0.001])
    edges = np.unique(np.r_[np.arange(101) / 100, tail, 1 - tail])
    q = np.concatenate(
        [(a + b) / 2 + (b - a) * x / 2 for a, b in zip(edges[:-1], edges[1:])]
    )
    weights = np.concatenate([(b - a) * w / 2 for a, b in zip(edges[:-1], edges[1:])])
    return (q, weights)


def conditional_reference(x, mean_a, q, case="original", device="cuda"):
    """Invert the conditional CDF after Gaussian convolution for every individual and intervention."""
    table = beta_table()
    u = (np.arange(16384) + 0.5) / 16384
    latent = torch.tensor(
        outcome_weights(x), dtype=torch.float64, device=device
    ) @ torch.tensor(
        (table[:, :-1] + table[:, 1:]) / 2, dtype=torch.float64, device=device
    )
    curves = []
    for a in DOSES:
        lam = np.logaddexp(0, a)
        if case == "original":
            width = mean_a + np.exp(a)
            low = 0
            values = width * latent
            resolution = 4096
        else:
            values = latent + lam * torch.tensor(
                perturbation(case, u), dtype=torch.float64, device=device
            )
            if case == "dispersion":
                low = -lam * np.sqrt(3)
                width = 1 + 2 * lam * np.sqrt(3)
            elif case == "upper_tail":
                low = 0
                width = 1 + lam * np.sqrt(12)
            else:
                low = -lam * np.sqrt(12)
                width = 1 + lam * np.sqrt(12)
            resolution = 8192
        position = ((values - low) / width * resolution).clamp(0, resolution)
        index = position.long()
        fraction = position - index
        mass = torch.zeros((len(x), resolution + 1), dtype=torch.float64, device=device)
        mass.scatter_add_(1, index, 1 - fraction)
        mass.scatter_add_(1, (index + 1).clamp(max=resolution), fraction)
        mass /= position.shape[1]
        dy = width / resolution
        radius = int(np.ceil(0.45 / dy))
        k = np.arange(-radius, radius + 1)
        noise = ndtr((k + 0.5) * dy / 0.05) - ndtr((k - 0.5) * dy / 0.05)
        noise /= noise.sum()
        length = mass.shape[1] + len(noise) - 1
        fft_length = 1 << (length - 1).bit_length()
        spectrum = torch.fft.rfft(
            torch.tensor(noise, dtype=torch.float64, device=device), n=fft_length
        )
        observed = torch.fft.irfft(
            torch.fft.rfft(mass, n=fft_length) * spectrum, n=fft_length
        )[:, :length].clamp(min=0)
        cdf = (observed / observed.sum(1, keepdim=True)).cumsum(1).contiguous()
        grid = (
            low
            + (torch.arange(length, dtype=torch.float64, device=device) - radius + 0.5)
            * dy
        )
        points = (
            torch.tensor(q, dtype=torch.float64, device=device)
            .expand(len(x), -1)
            .contiguous()
        )
        idx = torch.searchsorted(cdf, points).clamp(1, length - 1)
        lo = torch.gather(cdf, 1, idx - 1)
        hi = torch.gather(cdf, 1, idx)
        fraction = torch.where(hi > lo, (points - lo) / (hi - lo), torch.zeros_like(lo))
        value = grid[idx - 1] + fraction * (grid[idx] - grid[idx - 1])
        curves.append(value.cpu().numpy() + 0.15 * a * interaction(x)[:, None])
    return np.array(curves)


def reconstruct(points, knots, mean, q):
    """Interpolate oracle quantiles, extend the tails, and apply mean calibration."""
    curve = np.stack([np.interp(q, knots, row) for row in points])
    edges = np.r_[0, knots, 1]
    augmented = np.column_stack((points[:, 0], points, points[:, -1]))
    integral = np.trapz(augmented, edges, axis=1)
    index = np.searchsorted(edges[1:], q, side="left").clip(0, len(edges) - 2)
    relative = (q - edges[index]) / (edges[index + 1] - edges[index])
    tent = 4 * np.minimum(relative, 1 - relative)
    return curve + (mean - integral)[:, None] * tent


def inverse_cdf(cdf, grid, q):
    q = np.asarray(q, float)
    index = np.searchsorted(cdf, q, side="left").clip(1, len(grid) - 1)
    lo, hi = (cdf[index - 1], cdf[index])
    fraction = np.divide(q - lo, hi - lo, out=np.zeros_like(q), where=hi > lo)
    return grid[index - 1] + fraction * (grid[index] - grid[index - 1])


def cdf_scores(cdf, grid):
    mean = grid[0] + np.trapz(1 - cdf, grid)
    q10, q90 = inverse_cdf(cdf, grid, [0.1, 0.9])
    below = np.r_[grid[grid < q10], q10]
    above = np.r_[q90, grid[grid > q90]]
    lower = q10 - 10 * np.trapz(np.interp(below, grid, cdf), below)
    upper = q90 + 10 * np.trapz(1 - np.interp(above, grid, cdf), above)
    return np.array([mean, lower, upper, q90 - q10])
