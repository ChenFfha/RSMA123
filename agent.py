"""
agent.py — DrQ-v2 (state-vector adaptation) for the RSMA-WNCS task.

Replaces the prior DSAC-T cascaded policy (init_net + refine_head,
distributional twin critic with CVaR, PID-Lagrangian soft constraints, and
the hybrid analytical/sampled gradient) with the minimal DDPG-style
formulation from facebookresearch/drqv2, adapted for low-dim state input
(no image encoder, no data augmentation).

Action layout (29 dim, unchanged from prior agent):
    a_norm ∈ [-1, 1]^29
        [0]      → α        (RSMA power split, affine-mapped to (α_th, ᾱ))
        [1:8]    → Kp_1     (diag PD residual, scaled by ±KP_BOUND)
        [8:15]   → Kd_1     (             ...        ±KD_BOUND)
        [15:22]  → Kp_2     (             ...        ±KP_BOUND)
        [22:29]  → Kd_2     (             ...        ±KD_BOUND)

The env composes  Φ_i = Φ_lqr_i + DELTA_SCALE · [diag(Kp_i)|diag(Kd_i)]
unchanged; only the actor / critic / loss surface changed here.

Algorithm core (drqv2 / drqv2.py + utils.py):
  • Actor: trunk (LayerNorm + Tanh) + 3-layer MLP → 29-d μ̂ = tanh(.)
           policy = TruncatedNormal(μ̂, σ(t)),  σ ∈ schedule
           sample with per-dim clip ±STDDEV_CLIP
  • Twin critic: trunk (LayerNorm + Tanh) shared encoder shape, then two
           independent Q heads (Q1, Q2). NO distributional output, NO σ head.
  • Critic target: r + γ^n · (1 - done) · min(Q1', Q2')(s', a')
           (n-step return + clipped double-Q; entropy term dropped)
           Loss: MSE(Q1, target) + MSE(Q2, target)
  • Actor loss: -min(Q1, Q2)(s, a_sampled).mean()   (deterministic PG,
           pathwise via reparameterised sample; NO entropy bonus)
  • Target sync: Polyak EMA, τ = TAU_TARGET (= 0.01).

Removed vs prior agent: log_prob bookkeeping, β_h / log_beta_h, CVaR head,
PIDLagrangian, _analytical_reward, hybrid-gradient `extras` path. Constraint
satisfaction (c_i = [ζ*_i − p_s,i]+) is no longer enforced — the focus is
"先收敛" (converge first) under the RSMA protocol; the soft constraint can
be re-introduced later as a fixed-weight reward penalty once a stable
controller exists.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as cfg
from analytical import feasible_alpha_range
from utils import TruncatedNormal


# Action layout indices — keep in sync with _decode and env.step.
_DU = cfg.DU
_ACT_DIM = 1 + 4 * _DU
_IDX_ALPHA = slice(0, 1)
_IDX_KP1   = slice(1, 1 + _DU)
_IDX_KD1   = slice(1 + _DU, 1 + 2 * _DU)
_IDX_KP2   = slice(1 + 2 * _DU, 1 + 3 * _DU)
_IDX_KD2   = slice(1 + 3 * _DU, 1 + 4 * _DU)


# ========================================================================
# Actor — deterministic μ̂ + scheduled exploration noise (TruncatedNormal)
# ========================================================================
class Actor(nn.Module):
    """trunk (LayerNorm + Tanh) → 3-layer MLP → tanh-bounded μ̂ ∈ [-1, 1]^29.

    The actor forward returns a *distribution* (TruncatedNormal(μ̂, σ));
    callers either `.sample(clip=…)` for exploration or `.mean` for eval.
    σ is supplied per-step from the linear schedule in train.py.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int = _ACT_DIM,
        hidden: int = cfg.HIDDEN_DIM,
        feature_dim: int = 50,
    ):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.Tanh(),
        )
        self.policy = nn.Sequential(
            nn.Linear(feature_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),      nn.ReLU(inplace=True),
            nn.Linear(hidden, act_dim),
        )
        # Small-init the final layer so initial μ ≈ 0 → action ≈ 0 →
        # PD residual ≈ 0 → controller is exactly the LQR baseline at
        # episode 1. Without this, Kaiming init gives initial μ ≈ 0.9
        # per dim and the policy starts at the bang-bang corner of the
        # action hypercube (which was the 2026-05-31 failure mode where
        # ‖δ‖ saturated to its theoretical max from the very first
        # gradient step).
        last = self.policy[-1]
        nn.init.uniform_(last.weight, -1e-3, 1e-3)
        nn.init.zeros_(last.bias)

    def forward(self, obs: torch.Tensor, stddev: float) -> TruncatedNormal:
        mu = torch.tanh(self.policy(self.trunk(obs)))
        std = torch.full_like(mu, float(stddev))
        return TruncatedNormal(mu, std)


# ========================================================================
# Twin Critic — concat(trunk(obs), a_norm) → 2× scalar Q
# ========================================================================
class Critic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int = _ACT_DIM,
        hidden: int = cfg.HIDDEN_DIM,
        feature_dim: int = 50,
    ):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.Tanh(),
        )
        self.Q1 = nn.Sequential(
            nn.Linear(feature_dim + act_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),                nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )
        self.Q2 = nn.Sequential(
            nn.Linear(feature_dim + act_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),                nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor, a_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        h = torch.cat([h, a_norm], dim=-1)
        return self.Q1(h).squeeze(-1), self.Q2(h).squeeze(-1)


# ========================================================================
# DrQ-v2 agent wrapper
# ========================================================================
class DrQv2Agent(nn.Module):
    """Container for actor + (online, target) critic with the three update
    primitives DrQ-v2 needs. Targets are soft-updated by Polyak averaging.

    Public methods used by train.py:
      • act(obs, stddev, eval_mode)        → action dict (alpha, Kp*, Kd*, a_norm)
      • _decode(a_norm)                    → same dict, used in seed phase
      • update_critic(...)                 → critic MSE loss (scalar tensor)
      • update_actor(obs, stddev)          → actor loss (scalar tensor)
      • update_targets(tau)                → in-place Polyak update
    """

    def __init__(
        self,
        obs_dim: int,
        hidden: int = cfg.HIDDEN_DIM,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = _ACT_DIM

        self.actor = Actor(obs_dim, self.act_dim, hidden)
        self.critic = Critic(obs_dim, self.act_dim, hidden)
        self.critic_target = Critic(obs_dim, self.act_dim, hidden)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        # Cache scalar α bounds (Python floats — feasible_alpha_range is
        # closed-form on cfg constants and doesn't depend on state).
        self.alpha_th, self.alpha_bar = feasible_alpha_range()

    # ------------------------------------------------------------------
    # Action decoding: a_norm ∈ [-1,1]^29  →  physical (α, Kp1, Kd1, Kp2, Kd2)
    # ------------------------------------------------------------------
    def _decode(self, a_norm: torch.Tensor) -> Dict[str, torch.Tensor]:
        # a_norm is (batch, 29). Affine-map [0] to (α_th, ᾱ); scale Kp/Kd
        # entries by their per-element bounds. Returned tensors are the
        # physical-unit values consumed by env.step.
        alpha = self.alpha_th + 0.5 * (a_norm[:, _IDX_ALPHA] + 1.0) * (self.alpha_bar - self.alpha_th)
        Kp1 = cfg.KP_BOUND * a_norm[:, _IDX_KP1]
        Kd1 = cfg.KD_BOUND * a_norm[:, _IDX_KD1]
        Kp2 = cfg.KP_BOUND * a_norm[:, _IDX_KP2]
        Kd2 = cfg.KD_BOUND * a_norm[:, _IDX_KD2]
        return {
            "alpha": alpha,
            "Kp1": Kp1, "Kd1": Kd1, "Kp2": Kp2, "Kd2": Kd2,
            "a_norm": a_norm,
        }

    def act(self, obs: torch.Tensor, stddev: float = 0.0,
            eval_mode: bool = False) -> Dict[str, torch.Tensor]:
        """If `stddev <= 0` or `eval_mode=True`, returns the deterministic μ
        (no exploration noise) — useful for evaluation and back-compat with
        callers that don't pass a schedule."""
        dist = self.actor(obs, max(float(stddev), 0.0))
        if eval_mode or stddev <= 0.0:
            a_norm = dist.mean
        else:
            a_norm = dist.sample(clip=cfg.STDDEV_CLIP)
        return self._decode(a_norm)

    # ------------------------------------------------------------------
    # Updates
    # ------------------------------------------------------------------
    def update_critic(
        self,
        obs: torch.Tensor,
        a_norm: torch.Tensor,
        reward: torch.Tensor,
        discount: float,
        next_obs: torch.Tensor,
        done: torch.Tensor,
        stddev: float,
    ) -> torch.Tensor:
        """Twin-Q MSE loss against the clipped-double-Q n-step target.

        `discount` should already incorporate γ^n; `done` (∈ {0,1}) masks
        the bootstrap for transitions that ended within the n-step window
        (NStepReplayBuffer sets it on terminal-flushed entries).
        """
        with torch.no_grad():
            next_dist = self.actor(next_obs, stddev)
            next_a = next_dist.sample(clip=cfg.STDDEV_CLIP)
            tQ1, tQ2 = self.critic_target(next_obs, next_a)
            target_V = torch.min(tQ1, tQ2)
            target_Q = reward + discount * (1.0 - done) * target_V
            # Safety clamp against critic overestimation runaway. With our
            # bounded reward (~[-0.7, 1.5]) and γ^200 horizon the true Q
            # is in [-61, 130]; we clamp with headroom. Without this the
            # 2026-05-31 GPU run saw Q drift to +23,000 by ep 1400.
            target_Q = target_Q.clamp(cfg.TARGET_Q_MIN, cfg.TARGET_Q_MAX)

        Q1, Q2 = self.critic(obs, a_norm)
        return F.mse_loss(Q1, target_Q) + F.mse_loss(Q2, target_Q)

    def update_actor(self, obs: torch.Tensor, stddev: float) -> torch.Tensor:
        """Deterministic policy-gradient loss: maximise min(Q1, Q2) along
        the reparameterised sample. Gradients flow into actor only (the
        critic's parameters are frozen elsewhere via no-grad on `obs`)."""
        dist = self.actor(obs, stddev)
        a_norm = dist.sample(clip=cfg.STDDEV_CLIP)
        Q1, Q2 = self.critic(obs, a_norm)
        Q = torch.min(Q1, Q2)
        return -Q.mean()

    def update_targets(self, tau: float = cfg.TAU_TARGET):
        for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
            pt.data.copy_(tau * p.data + (1.0 - tau) * pt.data)


# Back-compat alias so older import paths (e.g. evaluate.py) keep working
# while we migrate. The new class is the canonical name.
HGSCDAgent = DrQv2Agent
