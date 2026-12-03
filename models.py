"NFR quantile-function networks and conditional normalizing flows."

import numpy as np
from scipy.interpolate import BSpline
import torch
from torch import nn


class MovingBatchNorm1d(nn.Module):

    def __init__(self, num_features, eps=0.0001, decay=0.1):
        super().__init__()
        self.eps = eps
        self.decay = decay
        self.weight = nn.Parameter(torch.zeros(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("step", torch.zeros(1))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x, logpx):
        mean = self.running_mean.clone().detach()
        var = self.running_var.clone().detach()
        if self.training:
            batch_mean = x.mean(0)
            batch_var = x.var(0)
            self.running_mean.sub_(
                self.decay * (self.running_mean - batch_mean.detach())
            )
            self.running_var.sub_(self.decay * (self.running_var - batch_var.detach()))
            self.step += 1
        outcomes = (x - mean) * torch.exp(-0.5 * torch.log(var + self.eps))
        outcomes = outcomes * torch.exp(self.weight) + self.bias
        logdet = -0.5 * torch.log(var + self.eps) + self.weight
        return (outcomes, logpx - logdet.expand_as(x).sum(1, keepdim=True))


class Gated_Linear(nn.Module):

    def __init__(self, dim_in, dim_out):
        super(Gated_Linear, self).__init__()
        self.linear = nn.Linear(dim_in, dim_out)
        self.bias = nn.Linear(1, dim_out, bias=False)
        self.gate = nn.Linear(1, dim_out)

    def forward(self, t, x):
        gate = torch.sigmoid(self.gate(t))
        return self.linear(x) * gate + self.bias(t)


class ODENet(nn.Module):

    def __init__(self, input_dim, cond_dim, hidden_dim, hidden_layer=2):
        super(ODENet, self).__init__()
        linear_layers = [Gated_Linear(input_dim + cond_dim, hidden_dim)]
        act_layers = [nn.Softplus()]
        for i in range(hidden_layer):
            linear_layers.append(Gated_Linear(hidden_dim, hidden_dim))
            act_layers.append(nn.Softplus())
        linear_layers.append(Gated_Linear(hidden_dim, input_dim))
        self.linear_layers = nn.ModuleList(linear_layers)
        self.act_layers = nn.ModuleList(act_layers)

    def forward(self, t, x, cond):
        dx = torch.cat([x, cond], dim=1)
        for l, layer in enumerate(self.linear_layers):
            dx = layer(t, dx)
            if l < len(self.linear_layers) - 1:
                dx = self.act_layers[l](dx)
        return dx


def basis(grid):
    j = len(grid)
    k = min(j, max(5, int(np.ceil(j / 5)) + 2))
    deg = min(3, k - 1)
    knots = np.r_[
        [grid[0]] * deg, np.linspace(grid[0], grid[-1], k - deg + 1), [grid[-1]] * deg
    ]
    return BSpline(knots, np.eye(k), deg)(grid).T


class Regressor(nn.Module):
    """Batched independent MLPs or one shared MLP; no weights shared across separate heads."""

    def __init__(self, name, grid, width):
        super().__init__()
        self.groups = 1
        hidden = [11, width, width]
        self.weight = nn.ParameterList()
        self.bias = nn.ParameterList()
        self.scale = nn.ParameterList()
        self.shift = nn.ParameterList()
        last = 11 if name == "NFR" else len(grid) // self.groups
        for i, j in zip(hidden, hidden[1:] + [last]):
            self.weight.append(
                nn.Parameter(
                    torch.empty(self.groups, i, j).uniform_(-(i ** (-0.5)), i ** (-0.5))
                )
            )
            self.bias.append(
                nn.Parameter(
                    torch.empty(self.groups, 1, j).uniform_(-(i ** (-0.5)), i ** (-0.5))
                )
            )
        for j in hidden[1:]:
            self.scale.append(nn.Parameter(torch.ones(self.groups, 1, j)))
            self.shift.append(nn.Parameter(torch.zeros(self.groups, 1, j)))
        if name == "NFR":
            b = torch.tensor(basis(grid), dtype=torch.float32)
            self.register_buffer("basis", b)
            self.alpha = nn.Parameter(torch.empty(last, len(b)))
            nn.init.xavier_uniform_(self.alpha)

    def forward(self, x):
        h = x.unsqueeze(0).expand(self.groups, -1, -1)
        for i, (w, b) in enumerate(zip(self.weight, self.bias)):
            h = torch.baddbmm(b, h, w)
            if i < len(self.scale):
                centered = h - h.mean(-1, keepdim=True)
                h = (
                    h
                    + self.scale[i] * centered / (h.std(-1, keepdim=True) + 1e-06)
                    + self.shift[i]
                )
                h = nn.functional.dropout(h.relu(), 0.1, self.training)
        if hasattr(self, "basis"):
            h = h @ self.alpha @ self.basis
        return h.transpose(0, 1).reshape(x.size(0), -1)


class ScalarFlow(nn.Module):
    """Paper's conditional Gaussian base and gated scalar ODE. Integrate state and exact trace."""

    def __init__(self, width):
        super().__init__()
        self.base = nn.Sequential(nn.Linear(10, width), nn.ReLU(), nn.Linear(width, 2))
        self.field = ODENet(1, 10, width)
        self.bn1 = MovingBatchNorm1d(1)
        self.bn2 = MovingBatchNorm1d(1)
        self.end = nn.Parameter(torch.ones(()))

    def rhs(self, t, sample_data, x):
        h = torch.cat((sample_data, x), 1)
        for i, layer in enumerate(self.field.linear_layers):
            gate = layer.gate(t).sigmoid()
            h = layer.linear(h) * gate + layer.bias(t)
            if i == 0:
                jac = layer.linear.weight[:, 0] * gate
            else:
                jac = nn.functional.linear(jac, layer.linear.weight) * gate
            if i < len(self.field.act_layers):
                jac = jac * h.sigmoid()
                h = nn.functional.softplus(h)
        return torch.cat((h, jac, 0.5 * h.square(), jac.square()), 1)

    def forward(self, sample_data, steps=2):
        x, a = (sample_data[:, :-1], sample_data[:, -1:])
        zero = torch.zeros_like(a)
        value, logdet1 = self.bn1(a, zero)
        state = torch.cat((value, zero, zero, zero), 1)
        dt = self.end.square() / steps
        for i in range(steps):
            t = (i * dt).reshape(1, 1)
            k1 = self.rhs(t, state[:, :1], x)
            k2 = self.rhs(t + dt / 2, state[:, :1] + k1[:, :1] * dt / 2, x)
            k3 = self.rhs(t + dt / 2, state[:, :1] + k2[:, :1] * dt / 2, x)
            k4 = self.rhs(t + dt, state[:, :1] + k3[:, :1] * dt, x)
            state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        value, neg_logdet = self.bn2(state[:, :1], logdet1 - state[:, 1:2])
        mean, scale = self.base(x).chunk(2, dim=1)
        scale = nn.functional.softplus(scale)
        logp = (
            -0.5 * ((value - mean) / scale).square()
            - scale.log()
            - 0.5 * np.log(2 * np.pi)
            - neg_logdet
        )
        return (logp, 0.1 * (state[:, 2] + state[:, 3]).mean())


class CoefficientNet(nn.Module):

    def __init__(self, v, monotone=True, initial=None):
        super().__init__()
        self.core = Regressor("NFR", np.arange(1, 10) / 10, 64)
        if v != 5:
            self.core.alpha = nn.Parameter(torch.empty(11, v))
            nn.init.xavier_uniform_(self.core.alpha)
        self.core.basis = torch.eye(v)
        self.monotone = monotone
        with torch.no_grad():
            self.core.weight[-1].mul_(0.01)
            self.core.bias[-1].zero_()
        initial = np.zeros(v) if initial is None else np.asarray(initial)
        if monotone:
            increments = np.maximum(np.diff(initial), 1e-06)
            initial = np.r_[initial[0], increments + np.log(-np.expm1(-increments))]
        self.register_buffer("offset", torch.tensor(initial, dtype=torch.float32))

    def forward(self, x):
        value = self.core(x) + self.offset
        if self.monotone:
            value = torch.cumsum(
                torch.cat((value[:, :1], nn.functional.softplus(value[:, 1:])), 1), 1
            )
        return value


def flow(width=32, spread=True):
    model = ScalarFlow(width)
    if spread:
        layers = model.field.linear_layers
        with torch.no_grad():
            for layer in layers:
                layer.gate.bias.fill_(2.0)
                layer.gate.weight.zero_()
                layer.bias.weight.zero_()
            first = layers[0].linear
            first.weight.mul_(0.15)
            slopes = torch.linspace(2.5, 4.0, width) * torch.where(
                torch.arange(width) % 2 == 0, 1.0, -1.0
            )
            first.weight[:, 0] = slopes
            first.bias.copy_(-slopes * torch.linspace(-2.5, 2.5, width))
            for layer in layers[1:-1]:
                layer.linear.weight.copy_(torch.eye(width))
                layer.linear.bias.zero_()
            layers[-1].linear.weight.mul_(0.08)
            layers[-1].linear.bias.zero_()
    return model
