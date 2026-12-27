"""ZILOT's model and planner, ported to plain PyTorch (Week 4 baseline, see qap/week4/zilot.py).

Ported from martius-lab/zilot (MIT, (c) 2024 Autonomous Learning Group), which adapts TD-MPC2
(Hansen et al.); the iCEM optimiser follows facebookresearch/mbrl-lib (MIT). Kept as in ZILOT:
  * goal-conditioned TD-MPC2 world model: SimNorm encoders for observations and (separately)
    goals, latent dynamics, two-hot reward and Q ensemble, Gaussian policy prior, the
    goal-to-goal value Vg and the two-stream value V(z, zg) = <phi(z), psi(zg)>;
  * reward -1 per step, 0 once the goal is reached, no discount, targets clamped to
    [-value_scale, 0];
  * losses 20 * consistency + 0.1 * reward + 0.1 * value over n_steps = 3 (weights rho^t),
    then the policy, Vg and V updates;
  * planner: iCEM (horizon 16, population 512, 6 elites, 4 iterations, momentum 0.1,
    colored noise beta 2, elites kept across iterations and calls, actions in [-1, 1]) maximising
    -OT(predicted + past states, goal sequence) with cost clip(-V / value_scale, 0, 1),
    log-domain Sinkhorn eps 0.02 and 500 iterations, goals out of reach of the plan dropped by
    the cumulative goal-to-goal time from Vg.
One change (Trainer.td_action = "data", the default): the TD target evaluates the next state at the
action the data took there, not at the policy's action. On our data the policy moved to the corners
of the action box, where Q is not trained, and every value stayed near 0 (diagnosed 2026-12-26).
"policy" is the original target. The planner never uses the policy, so with "data" it is not trained.
Not ported: the decoders (visualisation, the ZILOT-h ablation), torchrl buffers, Hydra.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- layers

class SimNorm(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        s = x.shape
        return F.softmax(x.view(*s[:-1], -1, self.dim), dim=-1).view(*s)


class NormedLinear(nn.Linear):
    def __init__(self, i, o, dropout: float = 0.0, act: Optional[nn.Module] = None):
        super().__init__(i, o)
        self.ln = nn.LayerNorm(o)
        self.act = act if act is not None else nn.Mish()
        self.drop = nn.Dropout(dropout) if dropout else None

    def forward(self, x):
        x = super().forward(x)
        if self.drop is not None:
            x = self.drop(x)
        return self.act(self.ln(x))


def mlp(i: int, hidden: List[int], o: int, act: Optional[nn.Module] = None, dropout: float = 0.0) -> nn.Sequential:
    dims = [i] + list(hidden)
    layers = [NormedLinear(dims[j], dims[j + 1], dropout=dropout if j == 0 else 0.0) for j in range(len(hidden))]
    layers.append(NormedLinear(dims[-1], o, act=act) if act is not None else nn.Linear(dims[-1], o))
    return nn.Sequential(*layers)


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * (torch.exp(x.abs()) - 1)


class TwoHot:
    """TD-MPC2's discrete regression: two-hot targets over bins in symlog space."""

    def __init__(self, num_bins: int, vmin: float, vmax: float):
        self.n, self.vmin, self.vmax = num_bins, vmin, vmax
        self.size = (vmax - vmin) / (num_bins - 1)

    def encode(self, x):                                       # x [..., 1] -> [..., n]
        x = symlog(x).clamp(self.vmin, self.vmax).squeeze(-1)
        idx = torch.floor((x - self.vmin) / self.size).long().clamp(0, self.n - 1)
        off = ((x - self.vmin) / self.size - idx.float()).unsqueeze(-1)
        out = torch.zeros(*x.shape, self.n, device=x.device)
        out.scatter_(-1, idx.unsqueeze(-1), 1 - off)
        out.scatter_add_(-1, (idx + 1).clamp(max=self.n - 1).unsqueeze(-1), off)
        return out

    def decode(self, logits):                                  # [..., n] -> [..., 1]
        bins = torch.linspace(self.vmin, self.vmax, self.n, device=logits.device)
        return symexp((F.softmax(logits, -1) * bins).sum(-1, keepdim=True))

    def loss(self, logits, target):                            # soft cross-entropy
        return -(self.encode(target) * F.log_softmax(logits, -1)).sum(-1, keepdim=True)


class RunningScale:
    """TD-MPC2's running 5-95 percentile range of Q, for the policy loss."""

    def __init__(self, tau: float):
        self.tau, self.value = tau, 1.0

    def update(self, x):
        q = torch.quantile(x.detach().float().flatten(), torch.tensor([0.05, 0.95], device=x.device))
        v = (q[1] - q[0]).clamp_min(1.0)
        self.value = self.value + self.tau * (v - self.value)

    def __call__(self, x):
        return x / self.value


# --------------------------------------------------------------------------- world model

DEFAULTS = dict(latent_dim=512, enc_dim=256, num_enc_layers=2, mlp_dim=512, simnorm_dim=8, num_q=5,
                dropout=0.01, num_bins=101, vmin=-10.0, vmax=10.0, log_std_min=-10.0, log_std_max=2.0,
                v_dim=512)


class WorldModel(nn.Module):
    def __init__(self, obs_dim: int, goal_dim: int, act_dim: int, value_scale: float, **kw):
        super().__init__()
        c = dict(DEFAULTS, **kw)
        self.cfg = dict(c, obs_dim=obs_dim, goal_dim=goal_dim, act_dim=act_dim, value_scale=value_scale)
        L, M, A = c["latent_dim"], c["mlp_dim"], act_dim
        enc_h = [c["enc_dim"]] * (c["num_enc_layers"] - 1)
        self._encoder = mlp(obs_dim, enc_h, L, act=SimNorm(c["simnorm_dim"]))
        self._goal_encoder = mlp(goal_dim, enc_h, L, act=SimNorm(c["simnorm_dim"]))
        self._dynamics = mlp(L + A, [M, M], L, act=SimNorm(c["simnorm_dim"]))
        self._reward = mlp(2 * L + A, [M, M], c["num_bins"])
        self._pi = mlp(2 * L, [M, M], 2 * A)
        self._Qs = nn.ModuleList([mlp(2 * L + A, [M, M], c["num_bins"], dropout=c["dropout"])
                                  for _ in range(c["num_q"])])
        self._Vg = mlp(2 * L, [M, M], c["num_bins"])
        self._V_phi = mlp(L, [M, M], c["v_dim"])
        self._V_psi = mlp(L, [M, M], c["v_dim"])
        for mod in self.modules():                             # TD-MPC2's weight_init
            if isinstance(mod, nn.Linear):
                nn.init.trunc_normal_(mod.weight, std=0.02)
                nn.init.zeros_(mod.bias)
        for q in self._Qs:                                     # TD-MPC2: zero-init last layers of Q / reward
            nn.init.zeros_(q[-1].weight)
        nn.init.zeros_(self._reward[-1].weight)
        self._target_Qs = copy.deepcopy(self._Qs).requires_grad_(False)
        self.two_hot = TwoHot(c["num_bins"], c["vmin"], c["vmax"])
        self.value_scale = float(value_scale)

    def train(self, mode: bool = True):
        super().train(mode)
        self._target_Qs.train(False)                           # no dropout in the target networks
        return self

    def encode(self, obs):
        return self._encoder(obs)

    def encode_goal(self, g):
        return self._goal_encoder(g)

    def next(self, z, a):
        return self._dynamics(torch.cat([z, a], -1))

    def reward(self, z, a, zg):
        return self._reward(torch.cat([z, a, zg], -1))

    def pi(self, z, zg):
        mu, log_std = self._pi(torch.cat([z, zg], -1)).chunk(2, -1)
        c = self.cfg
        log_std = c["log_std_min"] + 0.5 * (c["log_std_max"] - c["log_std_min"]) * (torch.tanh(log_std) + 1)
        eps = torch.randn_like(mu)
        a = mu + eps * log_std.exp()
        # as in TD-MPC2: the summed residual is scaled by the action dimension
        log_prob = ((-0.5 * eps.pow(2) - log_std).sum(-1, keepdim=True) - 0.5 * math.log(2 * math.pi)) * mu.shape[-1]
        mu, a = torch.tanh(mu), torch.tanh(a)
        log_prob = log_prob - torch.log(F.relu(1 - a.pow(2)) + 1e-6).sum(-1, keepdim=True)
        return mu, a, log_prob

    def Q(self, z, a, zg, target: bool = False, return_type: str = "min"):
        """return_type: 'all' (logits [num_q, ..., bins]), 'min' / 'avg' of two random heads."""
        x = torch.cat([z, a, zg], -1)
        heads = self._target_Qs if target else self._Qs
        if return_type == "all":
            return torch.stack([q(x) for q in heads])
        i = torch.randperm(len(heads))[:2].tolist()
        q1, q2 = (self.two_hot.decode(heads[j](x)) for j in i)
        return torch.min(q1, q2) if return_type == "min" else (q1 + q2) / 2

    def Vg(self, zg1, zg2):
        return self.two_hot.decode(self._Vg(torch.cat([zg1, zg2], -1)))

    def V(self, z, zg):
        """Two-stream value in steps (<= 0): <phi(z), psi(zg)>."""
        return (self._V_phi(z) * self._V_psi(zg)).sum(-1, keepdim=True)

    @torch.no_grad()
    def soft_update(self, tau: float):
        for p, tp in zip(self._Qs.parameters(), self._target_Qs.parameters()):
            tp.lerp_(p, tau)


class Trainer:
    """TD-MPC2.update of ZILOT, one batch of (n_steps + 1)-long sub-trajectories."""

    def __init__(self, model: WorldModel, lr: float = 3e-4, enc_lr_scale: float = 0.3, rho: float = 0.5,
                 tau: float = 0.01, grad_clip: float = 20.0, consistency_coef: float = 20.0,
                 reward_coef: float = 0.1, value_coef: float = 0.1, entropy_coef: float = 1e-4,
                 td_action: str = "data"):
        assert td_action in ("data", "policy")
        self.m, self.td_action = model, td_action
        enc = list(model._encoder.parameters()) + list(model._goal_encoder.parameters())
        enc_ids = {id(p) for p in enc}
        main = [p for n, p in model.named_parameters()
                if id(p) not in enc_ids and not n.startswith(("_target_Qs", "_pi", "_Vg", "_V_"))]
        self.opt = torch.optim.Adam([{"params": enc, "lr": lr * enc_lr_scale}, {"params": main}], lr=lr)
        self.pi_opt = torch.optim.Adam(model._pi.parameters(), lr=lr, eps=1e-5)
        self.v_opt = torch.optim.Adam(list(model._Vg.parameters()) + list(model._V_phi.parameters())
                                      + list(model._V_psi.parameters()), lr=lr)
        self.scale = RunningScale(tau)
        self.rho, self.tau, self.clip = rho, tau, grad_clip
        self.cc, self.rc, self.vc, self.ec = consistency_coef, reward_coef, value_coef, entropy_coef

    @torch.no_grad()
    def td_target(self, next_z, zg, done, next_done, next_action):
        m = self.m
        r = -torch.ones_like(done, dtype=torch.float32)
        a = next_action if self.td_action == "data" else m.pi(next_z, zg)[1]
        td = r + m.Q(next_z, a, zg, target=True, return_type="min")
        td = torch.where(next_done, r, td)
        td = torch.where(done, torch.zeros_like(td), td)
        return td.clamp(-m.value_scale, 0.0)

    def update(self, b: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """b: obs [T+1, B, O], ag [T+1, B, G], goal [T+1, B, G] (one goal per time step), action [T+1, B, A],
        done / next_done [T, B, 1] (bool): achieved goal of s_t / s_{t+1} equals goal_t."""
        m = self.m
        T = b["done"].shape[0]
        action = b["action"][:T]
        m.train()
        w = torch.tensor([self.rho ** t for t in range(T + 1)], device=b["obs"].device)
        wT = w[:T].view(T, 1, 1)
        with torch.no_grad():
            next_z = m.encode(b["obs"][1:])
            all_zg = m.encode_goal(b["goal"])
            zag = m.encode_goal(b["ag"][:-1])
            td = self.td_target(next_z, all_zg[:-1], b["done"], b["next_done"], b["action"][1:])
        zs = [m.encode(b["obs"][0])]
        cons = 0.0
        for t in range(T):
            zs.append(m.next(zs[-1], action[t]))
            cons = cons + w[t] * F.mse_loss(zs[-1], next_z[t])
        zs = torch.stack(zs)                                             # [T+1, B, L]
        _zs = zs[:-1]
        zg = m.encode_goal(b["goal"][:-1])
        qs = m.Q(_zs, action, zg, return_type="all")                # [Q, T, B, bins]
        rew = m.reward(_zs, action, zg)
        # .mean() already averages over the T steps, as the 1 / n_steps factors of the original
        cons = cons / T
        rew_loss = (m.two_hot.loss(rew, -1.0 + b["done"].float()) * wT).mean()
        val_loss = sum((m.two_hot.loss(q, td) * wT).mean() for q in qs) / len(qs)
        loss = self.cc * cons + self.rc * rew_loss + self.vc * val_loss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_([p for g in self.opt.param_groups for p in g["params"]], self.clip)
        self.opt.step()

        pi_loss = 0.0
        if self.td_action == "policy":                                   # policy prior, on all T + 1 latents
            zd = zs.detach()
            _, a, logp = m.pi(zd, all_zg)
            q = m.Q(zd, a, all_zg, return_type="avg")
            self.scale.update(q[0])
            pi_loss = ((self.ec * logp - self.scale(q)).mean(dim=(1, 2)) * w).mean()
            self.pi_opt.zero_grad(set_to_none=True)
            pi_loss.backward()
            nn.utils.clip_grad_norm_(m._pi.parameters(), self.clip)
            self.pi_opt.step()

        # Vg(achieved goal_t, goal_t) and V(z_t, goal_t) fit the TD targets
        zd, zgd = _zs.detach(), zg.detach()
        vg_loss = (m.two_hot.loss(m._Vg(torch.cat([zag, zgd], -1)), td) * wT).mean()
        v_loss = (((m.V(zd, zgd) - td) / m.value_scale).pow(2) * wT).mean()
        self.v_opt.zero_grad(set_to_none=True)
        (vg_loss + v_loss).backward()
        nn.utils.clip_grad_norm_(m._Vg.parameters(), self.clip)
        nn.utils.clip_grad_norm_([*m._V_phi.parameters(), *m._V_psi.parameters()], self.clip)
        self.v_opt.step()
        m.soft_update(self.tau)
        return dict(consistency=float(cons), reward=float(rew_loss), value=float(val_loss), pi=float(pi_loss),
                    vg=float(vg_loss), v=float(v_loss), grad_norm=float(gn), td_mean=float(td.mean()))


# --------------------------------------------------------------------------- optimal transport

def sinkhorn_log(a, b, M, eps: float = 0.02, iters: int = 500, tau_a: float = 1.0, tau_b: float = 1.0):
    """Log-domain (unbalanced) Sinkhorn as in ZILOT's ot_util.sinkhorn_log_unbalanced.
    a [B, n] (zeros allowed), b [m] or [B, m], M [B, n, m]. tau = 1: balanced. Returns cost [B], plan.
    Rows without mass keep logu = 0 during the iterations and are removed from the plan, as there."""
    if b.dim() == 1:
        b = b[None].expand(M.shape[0], -1)
    ra, rb = (1.0 if t == 1.0 else (t / (1 - t)) / (t / (1 - t) + eps) for t in (tau_a, tau_b))
    zero = a == 0.0
    la, lb = torch.where(zero, torch.ones_like(a), a).log(), torch.log(b)
    Mr = -M / eps
    logu = torch.zeros_like(a)
    logv = torch.zeros_like(b)
    for _ in range(iters):
        logu = ra * torch.where(zero, logu, la - torch.logsumexp(Mr + logv[:, None, :], dim=2))
        logv = rb * (lb - torch.logsumexp(Mr + logu[:, :, None], dim=1))
    pi = torch.exp(logu[:, :, None] + Mr + logv[:, None, :])
    pi = pi.masked_fill(zero[:, :, None], 0.0)
    return (pi * M).sum((1, 2)), pi


# --------------------------------------------------------------------------- iCEM

def colored_noise(beta: float, shape, device):
    """Gaussian noise with power spectrum 1/f^beta along the last axis (unit variance)."""
    n = shape[-1]
    f = torch.fft.rfftfreq(n, device=device)
    f[0] = 1.0 / n
    s = f.pow(-beta / 2.0)
    w = s[1:].clone()
    w[-1] *= (1 + (n % 2)) / 2.0
    sigma = 2 * torch.sqrt((w ** 2).sum()) / n
    sr = torch.randn(*shape[:-1], len(f), device=device) * s
    si = torch.randn(*shape[:-1], len(f), device=device) * s
    if n % 2 == 0:
        si[..., -1] = 0
    si[..., 0] = 0
    return torch.fft.irfft(torch.complex(sr, si), n=n, dim=-1) / sigma


class ICEM:
    def __init__(self, horizon: int, act_dim: int, device, population: int = 512, elite_ratio: float = 0.01,
                 iterations: int = 4, alpha: float = 0.1, keep_elite_frac: float = 1.0, noise_beta: float = 2.0,
                 lb: float = -1.0, ub: float = 1.0, init_std=None):
        """init_std: std of the first iteration's samples, a number or one per action dimension
        (None: a quarter of the action range, as in ZILOT)."""
        self.H, self.A, self.dev = horizon, act_dim, device
        self.pop, self.iters, self.alpha, self.beta = population, iterations, alpha, noise_beta
        self.n_elite = max(1, math.ceil(population * elite_ratio))
        self.n_keep = math.ceil(keep_elite_frac * self.n_elite)
        self.lb, self.ub = lb, ub
        std = (ub - lb) / 4 if init_std is None else init_std
        self.var0 = torch.as_tensor(std, dtype=torch.float32, device=device).expand(act_dim).pow(2)
        self.reset()

    def reset(self):
        self.kept = None

    @torch.no_grad()
    def optimize(self, objective) -> torch.Tensor:
        mu = torch.full((self.H, self.A), (self.lb + self.ub) / 2, device=self.dev)
        var = self.var0.expand(self.H, self.A).clone()
        best, best_v = None, -float("inf")
        for i in range(self.iters):
            noise = colored_noise(self.beta, (self.pop, self.A, self.H), self.dev).transpose(1, 2)
            pop = (mu + noise * var.sqrt()).clamp(self.lb, self.ub)
            if self.kept is not None and self.n_keep:
                k = min(self.n_keep, len(self.kept))
                if i == 0:                                     # shift last call's elites by one step
                    pop[:k, :-1] = self.kept[:k, 1:]
                elif i == self.iters - 1:                      # last iteration: try the mean itself
                    pop[0] = mu
                else:
                    pop[:k] = self.kept[:k]
            vals = objective(pop)
            vals = torch.nan_to_num(vals, nan=-1e10)
            top = torch.topk(vals, self.n_elite).indices
            elite = pop[top]
            if vals[top[0]] > best_v:
                best_v, best = float(vals[top[0]]), pop[top[0]].clone()
            mu = self.alpha * mu + (1 - self.alpha) * elite.mean(0)
            var = self.alpha * var + (1 - self.alpha) * elite.var(0, unbiased=False)
            self.kept = elite
        self.best_value = best_v
        return best


# --------------------------------------------------------------------------- ZILOT objective

class ZILOTPlanner:
    """MPC with ZILOT's objective; call reset(goals) once per episode, then act(obs)."""

    def __init__(self, model: WorldModel, horizon: int = 16, eps: float = 0.02, iters: int = 500, **icem):
        self.m = model
        self.H, self.eps, self.iters = horizon, eps, iters
        self.opt = ICEM(horizon, model.cfg["act_dim"], next(model.parameters()).device, **icem)

    @torch.no_grad()
    def reset(self, goals: torch.Tensor):
        """goals [T, goal_dim] (the first one is the start)."""
        self.m.eval()
        self.g = self.m.encode_goal(goals)
        t = self.m.Vg(self.g[:-1], self.g[1:]).squeeze(-1).neg().clamp_min(0.0)
        self.g_time = torch.cat([torch.zeros(1, device=t.device), t]).cumsum(0)
        self.v = None                                          # [k, T] V of the visited states
        self.opt.reset()

    def _rollout(self, z, act):                                # z [L], act [B, H, A] -> [B, H, L]
        zs = []
        z = z[None].expand(act.shape[0], -1)
        for h in range(act.shape[1]):
            z = self.m.next(z, act[:, h])
            zs.append(z)
        return torch.stack(zs, 1)

    @torch.no_grad()
    def observe(self, obs: torch.Tensor) -> None:
        """Add a visited state (once per decision) and set up the objective from there."""
        z = self.z = self.m.encode(obs[None])[0]
        v_now = self.m.V(z[None].expand(len(self.g), -1), self.g).squeeze(-1)
        if self.v is None:
            self.v = v_now[None]
            self.g_time = self.g_time + v_now[0].neg().clamp_min(0.0)       # time to the first goal
        else:
            self.v = torch.cat([self.v, v_now[None]], 0)
        k = self.v.shape[0] - 1                                # decisions taken so far
        H = self.H
        reach = k + H
        g_mask = (self.g_time < reach).roll(1, 0)
        g_mask[0] = True
        self.v_past = self.v[:, g_mask]
        self.n_mass = k + int(math.floor(max(1.0, min(H, float(self.g_time[-1]) - k))))
        self.psi_g = self.m._V_psi(self.g[g_mask])

    @torch.no_grad()
    def cost(self, f: torch.Tensor) -> torch.Tensor:
        """OT cost of the visited states followed by the latents f [B, H, L]: [B], in units of value_scale."""
        B, Tm = f.shape[0], self.psi_g.shape[0]
        v_fg = torch.einsum("bhd,td->bht", self.m._V_phi(f), self.psi_g)    # = V(f, g), [B, H, Tm]
        c = torch.cat([self.v_past[None].expand(B, -1, -1), v_fg], 1)
        c = (c.neg().clamp_min(0.0) / self.m.value_scale).clamp(0.0, 1.0)
        a = torch.zeros(B, c.shape[1], device=c.device)                      # k + 1 visited + H predicted
        a[:, : self.n_mass] = 1.0 / self.n_mass
        b = torch.full((Tm,), 1.0 / Tm, device=c.device)
        return sinkhorn_log(a, b, c, self.eps, self.iters)[0]

    @torch.no_grad()
    def plan(self) -> torch.Tensor:
        """Best action sequence [H, A] from the last observed state; its predicted cost is -opt.best_value."""
        return self.opt.optimize(lambda act: -self.cost(self._rollout(self.z, act)))

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        self.observe(obs)
        return self.plan()[0]


def save_model(path, model: WorldModel, extra: Dict) -> None:
    torch.save(dict(cfg=model.cfg, state_dict=model.state_dict(), **extra), str(path))


def load_model(path, device) -> Tuple[WorldModel, Dict]:
    ck = torch.load(str(path), map_location=device, weights_only=False)
    c = dict(ck["cfg"])
    m = WorldModel(c.pop("obs_dim"), c.pop("goal_dim"), c.pop("act_dim"), c.pop("value_scale"), **c).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck
