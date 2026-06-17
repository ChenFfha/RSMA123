"""
splitter.py -- Offline IB splitter (Section IV.D, Proposition 2).

Q trainable scoring parameters theta in R^Q.  Each coordinate is gated
INDEPENDENTLY via a Binary Concrete (relaxed Bernoulli) distribution; no
target cardinality is imposed.  The cardinality

        Q1  =  ||m*||_0  =  | { j : theta_j > 0 } |

emerges from the IB tradeoff: larger beta_IB retains more coordinates.

IB loss (eq 53, L0-relaxed compression, scale-normalised):
    L = I(s1; s_{1,1})  -  beta_IB * I(s_{1,1}; T)
with
    I(s1; s_{1,1}) approx  ||m||_1 / Q  =  mean_j m_j   in [0, 1]
        (continuous relaxation of ||m||_0 / Q; the 1/Q normalisation
        keeps the compression term in the same unit range as the
        InfoNCE lower bound (nats, bounded by log(batch)=5.5 at
        B=256), so beta_IB stays in the conventional [0.1, 10]
        range used across the IB/VIB literature.)
    I(s_{1,1}; T)  >=     InfoNCE lower bound via c_phi(s1 odot m, T)

At deployment, the mask is hard-binarised:
        m*_j = 1  iff  theta_j > 0.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple

import config as cfg


# ========================================================================
# Binary Concrete (relaxed Bernoulli) gate -- per-coordinate, no target K
# ========================================================================
def concrete_gate(
    logits: torch.Tensor,
    tau: float = 1.0,
    hard: bool = False,
) -> torch.Tensor:
    """
    Independent binary gate per coordinate via the Concrete relaxation
    (Maddison et al., 2017; Jang et al., 2017).

    m_j = sigmoid( (theta_j + g_j) / tau )   with  g_j ~ Logistic(0, 1).

    Properties:
      - tau -> 0: mask becomes hard Bernoulli,  m_j = 1{theta_j + g_j > 0}.
      - tau large: smooth gate, more explorative.
      - No target cardinality: ||m||_0 is determined by theta's sign pattern.

    Args:
        logits: (Q,) scoring parameters theta.
        tau:    temperature; annealed from 1.0 -> 0.1 during training.
        hard:   if True, return a straight-through hard mask.
    Returns:
        m: (Q,) soft (or hard-through) gate in [0,1].
    """
    u = torch.rand_like(logits).clamp(1e-20, 1.0 - 1e-20)
    logistic_noise = torch.log(u) - torch.log1p(-u)   # Logistic(0,1)
    m = torch.sigmoid((logits + logistic_noise) / tau)
    if hard:
        hard_m = (logits > 0.0).float()
        m = hard_m - m.detach() + m                   # straight-through
    return m


def hard_gate(logits: torch.Tensor) -> torch.Tensor:
    """Deployment mask: m*_j = 1 iff theta_j > 0."""
    return (logits > 0.0).float()


# ========================================================================
# InfoNCE critic network -- input dim is Q (not Q1), since the soft mask
# keeps all Q coords (with most near zero for deselected ones).
# ========================================================================
class InfoNCECritic(nn.Module):
    """Separable MLP critic:  f(z, t) = phi_s(z)^T phi_t(t) / sqrt(d).

    Separable form (van den Oord 2018 eq 6 / Ma & Collins 2018) is usually a
    tighter InfoNCE estimator than a joint MLP because it disentangles the
    'representation of z' from the 'similarity with t', giving a cleaner
    gradient signal for gating."""

    def __init__(self, dim_s: int = cfg.Q, dim_t: int = cfg.DX,
                 hidden: int = 256, out_dim: int = 64):
        super().__init__()
        self.phi_s = nn.Sequential(
            nn.Linear(dim_s, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
        self.phi_t = nn.Sequential(
            nn.Linear(dim_t, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
        self.scale = out_dim ** -0.5

    def forward(self, s11: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        zs = self.phi_s(s11)
        zt = self.phi_t(t)
        return (zs * zt).sum(dim=-1) * self.scale

    def pairwise_scores(self, s11: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Return (B, B) matrix of all pairs in the batch."""
        zs = self.phi_s(s11)                  # (B, d)
        zt = self.phi_t(t)                    # (B, d)
        return (zs @ zt.T) * self.scale       # (B, B)


# ========================================================================
# IB Splitter module
# ========================================================================
class IBSplitter(nn.Module):
    """
    Variable-cardinality IB splitter.

    theta in R^Q  (scoring parameter, one per coordinate)
    c_phi         (InfoNCE critic, lower-bounds I(s_{1,1}; T))
    beta_IB       (IB tradeoff; larger => retain more coords)

    The splitter has no explicit Q1 argument; Q1 emerges as ||m*||_0
    after training (see Table I footnote, eq 53 discussion in paper).
    """

    def __init__(
        self,
        Q: int = cfg.Q,
        dim_target: int = cfg.DX,
        beta_ib: float = cfg.BETA_IB,
        theta_init: float = 1.0,
    ):
        super().__init__()
        self.Q = Q
        self.beta_ib = beta_ib

        # theta_init = 1.0 -> sigmoid(1) ~ 0.73, so most coords are active
        # initially (good InfoNCE signal) while staying in the non-saturated
        # region of sigmoid where gradients can still push theta down.
        self.theta = nn.Parameter(theta_init + 0.05 * torch.randn(Q))
        self.critic = InfoNCECritic(dim_s=Q, dim_t=dim_target)

    def get_soft_mask(self, tau: float = 1.0) -> torch.Tensor:
        return concrete_gate(self.theta, tau=tau)

    def get_hard_mask(self) -> torch.Tensor:
        return hard_gate(self.theta)

    def split(
        self,
        s1: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Form the two sub-streams at inference time.

        With a hard binary mask of cardinality Q1 = sum(mask):
            s_{1,1} = s1[:, mask == 1]   shape (batch, Q1)
            s_{1,2} = s1[:, mask == 0]   shape (batch, Q-Q1)

        For training-time soft masks, just return s1 odot mask (still Q-dim);
        this is what compute_loss uses.
        """
        if mask.dtype == torch.bool or ((mask == 0) | (mask == 1)).all():
            top_idx = torch.where(mask > 0.5)[0]
            bot_idx = torch.where(mask <= 0.5)[0]
            return s1[:, top_idx], s1[:, bot_idx]
        return s1 * mask.unsqueeze(0), s1 * (1.0 - mask).unsqueeze(0)

    def compute_loss(
        self,
        s1: torch.Tensor,
        targets: torch.Tensor,
        tau: float = 1.0,
        compression_weight: float = 1.0,
    ) -> Tuple[torch.Tensor, dict]:
        """
        IB loss (eq 53, L0-relaxed + scale-normalised compression):
            L = mean_j(m_j)  -  beta_IB * InfoNCE(s1 odot m, T)

        mean_j(m_j) = ||m||_1 / Q  -> Q1/Q in the hard limit, bounded in
        [0, 1], so both terms share the same unit range (~nats).  beta_IB
        therefore lives in the conventional IB/VIB range [0.1, 10];
        larger beta_IB retains more task-relevant dimensions.
        """
        batch = s1.shape[0]
        m = self.get_soft_mask(tau=tau)                  # (Q,)
        z = s1 * m.unsqueeze(0)                          # (B, Q)

        # ----- I(s1; s_{1,1}) upper bound: normalised L0 relaxation -----
        I_compression = m.mean()                         # in [0, 1]  (= Q1/Q at hard limit)

        # ----- I(s_{1,1}; T) lower bound: InfoNCE (separable) -----
        all_scores = self.critic.pairwise_scores(z, targets)   # (B, B)
        scores_pos = torch.diagonal(all_scores)
        log_sum_exp = torch.logsumexp(all_scores, dim=1)
        I_task_lb = (scores_pos - log_sum_exp).mean() + float(np.log(batch))

        loss = compression_weight * I_compression - self.beta_ib * I_task_lb

        stats = {
            "loss":           float(loss.item()),
            "I_compression":  float(I_compression.item()),
            "I_task_lb":      float(I_task_lb.item()),
            "soft_card":      float(m.sum().item()),
            "hard_card":      int((self.theta > 0).sum().item()),
        }
        return loss, stats


# ========================================================================
# Training function
# ========================================================================
def train_splitter(
    feature_dataset: torch.Tensor,
    target_dataset: torch.Tensor,
    epochs: int = cfg.SPLITTER_EPOCHS,
    batch_size: int = cfg.SPLITTER_BATCH,
    lr: float = cfg.SPLITTER_LR,
    tau_init: float = cfg.GUMBEL_TAU_INIT,
    tau_min: float = cfg.GUMBEL_TAU_MIN,
    beta_ib: float = cfg.BETA_IB,
    warmup_frac: float = 0.2,
    device: torch.device = torch.device("cpu"),
    log_every: int = 20,
) -> Tuple[IBSplitter, torch.Tensor]:
    """
    Train the IB splitter offline.  Returns the trained module and the
    frozen hard mask (whose |.|_0 is the learned Q1).

    Training schedule:
      * Epoch <  warmup_frac * epochs : compression_weight = 0
        -- critic-only warmup so InfoNCE latches onto the task signal.
      * Epoch >= warmup_frac * epochs : compression_weight ramps linearly
        from 0 to 1 over the next warmup_frac * epochs, then stays at 1.
    """
    N = feature_dataset.shape[0]
    dim_t = target_dataset.shape[1]

    splitter = IBSplitter(
        Q=cfg.Q, dim_target=dim_t, beta_ib=beta_ib,
    ).to(device)
    # separate LRs: theta needs a bigger step than critic because sigmoid
    # derivative saturates; empirically ~10x works well.
    optimizer = torch.optim.Adam([
        {"params": [splitter.theta],              "lr": lr * 10.0},
        {"params": splitter.critic.parameters(),  "lr": lr},
    ])

    feature_dataset = feature_dataset.to(device)
    target_dataset = target_dataset.to(device)

    warmup_epochs = int(warmup_frac * epochs)
    ramp_epochs = int(warmup_frac * epochs)

    history = {
        "epoch": [], "tau": [], "cw": [],
        "loss": [], "I_compression": [], "I_task_lb": [],
        "soft_card": [], "hard_card": [],
    }

    for epoch in range(epochs):
        tau = max(tau_min, tau_init * (1.0 - epoch / epochs))
        if epoch < warmup_epochs:
            cw = 0.0
        elif epoch < warmup_epochs + ramp_epochs:
            cw = (epoch - warmup_epochs) / max(1, ramp_epochs)
        else:
            cw = 1.0

        idx = torch.randint(0, N, (batch_size,), device=device)
        loss, stats = splitter.compute_loss(
            feature_dataset[idx], target_dataset[idx],
            tau=tau, compression_weight=cw,
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(splitter.parameters(), 5.0)
        optimizer.step()

        history["epoch"].append(epoch + 1)
        history["tau"].append(tau)
        history["cw"].append(cw)
        history["loss"].append(stats["loss"])
        history["I_compression"].append(stats["I_compression"])
        history["I_task_lb"].append(stats["I_task_lb"])
        history["soft_card"].append(stats["soft_card"])
        history["hard_card"].append(stats["hard_card"])

        if (epoch + 1) % log_every == 0 or epoch == 0:
            print(
                f"  epoch {epoch + 1:4d}/{epochs}  "
                f"cw={cw:.2f}  tau={tau:.2f}  "
                f"I_cmp={stats['I_compression']:+7.3f}  "
                f"I_task={stats['I_task_lb']:+6.3f}  "
                f"|m|_1={stats['soft_card']:6.1f}  "
                f"Q1={stats['hard_card']:3d}"
            )

    mask_star = splitter.get_hard_mask().detach()
    Q1_learned = int(mask_star.sum().item())
    print(f"[Splitter] training done. Learned Q1 = ||m*||_0 = {Q1_learned} / {cfg.Q}.")
    return splitter, mask_star, history
