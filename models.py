import numpy as np
import torch
from torch import nn


class MovingBatchNorm1d(nn.Module):
    def __init__(self, num_features, eps=0.0001, decay=0.1):
        super().__init__()
        self.eps = eps
        self.decay = decay
        self.weight = nn.Parameter(torch.zeros(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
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
        outcomes = (x - mean) * torch.exp(-0.5 * torch.log(var + self.eps))
        outcomes = outcomes * torch.exp(self.weight) + self.bias
        logdet = -0.5 * torch.log(var + self.eps) + self.weight
        return (outcomes, logpx - logdet.expand_as(x).sum(1, keepdim=True))


class GatedLinear(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.linear = nn.Linear(dim_in, dim_out)
        self.bias = nn.Linear(1, dim_out, bias=False)
        self.gate = nn.Linear(1, dim_out)

    def forward(self, t, h, jac):
        gate = self.gate(t).sigmoid()
        h = self.linear(h) * gate + self.bias(t)
        if jac is None:
            jac = self.linear.weight[:, 0] * gate
        else:
            jac = nn.functional.linear(jac, self.linear.weight) * gate
        return h, jac


class Regressor(nn.Module):
    def __init__(self, output_dim, width=64):
        super().__init__()
        hidden = [11, width, width]
        self.weight = nn.ParameterList()
        self.bias = nn.ParameterList()
        self.scale = nn.ParameterList()
        self.shift = nn.ParameterList()
        for i, j in zip(hidden, hidden[1:] + [output_dim]):
            self.weight.append(
                nn.Parameter(torch.empty(1, i, j).uniform_(-(i ** (-0.5)), i ** (-0.5)))
            )
            self.bias.append(
                nn.Parameter(torch.empty(1, 1, j).uniform_(-(i ** (-0.5)), i ** (-0.5)))
            )
        for j in hidden[1:]:
            self.scale.append(nn.Parameter(torch.ones(1, 1, j)))
            self.shift.append(nn.Parameter(torch.zeros(1, 1, j)))

    def hidden(self, x):
        h = x.unsqueeze(0)
        for i in range(len(self.scale)):
            h = torch.baddbmm(self.bias[i], h, self.weight[i])
            centered = h - h.mean(-1, keepdim=True)
            h = (
                h
                + self.scale[i] * centered / (h.std(-1, keepdim=True) + 1e-06)
                + self.shift[i]
            )
            h = nn.functional.dropout(h.relu(), 0.1, self.training)
        return h

    def forward(self, x):
        h = torch.baddbmm(self.bias[-1], self.hidden(x), self.weight[-1])
        return h.transpose(0, 1).reshape(x.size(0), -1)


class ScalarFlow(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.base = nn.Sequential(nn.Linear(10, width), nn.ReLU(), nn.Linear(width, 2))
        self.field = nn.ModuleList(
            [
                GatedLinear(11, width),
                GatedLinear(width, width),
                GatedLinear(width, width),
                GatedLinear(width, 1),
            ]
        )
        self.bn1 = MovingBatchNorm1d(1)
        self.bn2 = MovingBatchNorm1d(1)
        self.end = nn.Parameter(torch.ones(()))

    def rhs(self, t, sample_data, x):
        h = torch.cat((sample_data, x), 1)
        jac = None
        for i, layer in enumerate(self.field):
            h, jac = layer(t, h, jac)
            if i < len(self.field) - 1:
                jac = jac * h.sigmoid()
                h = nn.functional.softplus(h)
        return torch.cat((h, jac, 0.5 * h.square(), jac.square()), 1)

    def forward(self, sample_data):
        steps = 4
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
    def __init__(self, v, initial):
        super().__init__()
        self.core = Regressor(11)
        self.core.alpha = nn.Parameter(torch.empty(11, 5))
        nn.init.xavier_uniform_(self.core.alpha)
        if v != 5:
            self.core.alpha = nn.Parameter(torch.empty(11, v))
            nn.init.xavier_uniform_(self.core.alpha)
        with torch.no_grad():
            self.core.weight[-1].mul_(0.01)
            self.core.bias[-1].zero_()
        increments = np.maximum(np.diff(initial), 1e-06)
        initial = np.r_[initial[0], increments + np.log(-np.expm1(-increments))]
        self.register_buffer("offset", torch.tensor(initial, dtype=torch.float32))

    def forward(self, x):
        value = (self.core(x).unsqueeze(0) @ self.core.alpha).squeeze(0) + self.offset
        return torch.cumsum(
            torch.cat((value[:, :1], nn.functional.softplus(value[:, 1:])), 1), 1
        )


def flow():
    width = 32
    model = ScalarFlow(width)
    layers = model.field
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
