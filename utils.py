"""
utils.py -- Helper functions for training and evaluation.

Contains:
  * Replay buffer
  * Running statistics normaliser
  * Seed setting
  * Checkpoint save/load
  * Logging utilities
"""

import torch
import numpy as np
import random
import os
import re
import json
from collections import deque
from typing import Dict, Tuple, Optional

import torch.distributions as pyd
from torch.distributions.utils import _standard_normal


# ========================================================================
# Replay buffer for off-policy RL
# ========================================================================
class ReplayBuffer:
    """
    Fixed-size replay buffer storing (obs, action, reward, next_obs, done).
    Optionally stores per-transition extras (e.g. channel realisations +
    per-slot entropies) needed to recompute the analytical reward A(α) at
    actor-update time for the hybrid gradient (Theorem 4).
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        act_dim: int,
        extras_dim: int = 0,
    ):
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.extras_dim = extras_dim

        self.obs = torch.zeros(capacity, obs_dim, dtype=torch.float32)
        self.act = torch.zeros(capacity, act_dim, dtype=torch.float32)
        self.rew = torch.zeros(capacity, dtype=torch.float32)
        self.next_obs = torch.zeros(capacity, obs_dim, dtype=torch.float32)
        self.done = torch.zeros(capacity, dtype=torch.float32)
        self.extras = (
            torch.zeros(capacity, extras_dim, dtype=torch.float32)
            if extras_dim > 0 else None
        )

        self.ptr = 0
        self.size = 0

    def push(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: float,
        next_obs: torch.Tensor,
        done: float,
        extras: Optional[np.ndarray] = None,
    ):
        """Add a transition to the buffer."""
        idx = self.ptr % self.capacity
        self.obs[idx] = obs.detach().cpu().squeeze(0)
        self.act[idx] = action.detach().cpu().squeeze(0)
        self.rew[idx] = reward
        self.next_obs[idx] = next_obs.detach().cpu().squeeze(0)
        self.done[idx] = done
        if self.extras is not None and extras is not None:
            self.extras[idx] = torch.as_tensor(extras, dtype=torch.float32)

        self.ptr += 1
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[torch.Tensor, ...]:
        """Sample a random mini-batch. Returns extras as 6th element when
        `extras_dim > 0`, otherwise the 5-tuple for backward-compat."""
        idx = np.random.randint(0, self.size, size=batch_size)
        out = (
            self.obs[idx].to(device),
            self.act[idx].to(device),
            self.rew[idx].to(device),
            self.next_obs[idx].to(device),
            self.done[idx].to(device),
        )
        if self.extras is not None:
            out = out + (self.extras[idx].to(device),)
        return out

    def __len__(self):
        return self.size


# ========================================================================
# Running mean / std normaliser
# ========================================================================
class RunningNormalizer:
    """Welford online algorithm for running mean and variance.

    Has a warmup period: while `count < warmup` the running stats are still
    updated but `normalize` returns the raw input (clipped). This avoids
    the early-training pathology where a single-sample mean/var divides by
    a noisy std, yielding nonsense normalised observations that send the
    actor's first gradient steps in random directions.
    """

    def __init__(self, shape: int, clip: float = 5.0, warmup: int = 1000):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 0
        self.clip = clip
        self.warmup = warmup

    def update(self, x: np.ndarray):
        """Update running statistics with a new observation."""
        if x.ndim == 1:
            x = x[np.newaxis, :]
        batch = x.shape[0]
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)

        total = self.count + batch
        delta = batch_mean - self.mean
        new_mean = self.mean + delta * batch / total
        m_a = self.var * self.count
        m_b = batch_var * batch
        M2 = m_a + m_b + delta ** 2 * self.count * batch / total
        new_var = M2 / total

        self.mean = new_mean
        self.var = np.maximum(new_var, 1e-6)
        self.count = total

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize tensor using running statistics (after warmup)."""
        if self.count < self.warmup:
            return torch.clamp(x, -self.clip, self.clip)
        mean_t = torch.from_numpy(self.mean).float().to(x.device)
        std_t = torch.from_numpy(np.sqrt(self.var)).float().to(x.device)
        return torch.clamp((x - mean_t) / std_t, -self.clip, self.clip)


# ========================================================================
# Seed setting
# ========================================================================
def set_seed(seed: int):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


# ========================================================================
# Checkpoint utilities
# ========================================================================
def save_checkpoint(
    path: str,
    agent,
    optimizer_actor,
    optimizer_critic,
    optimizer_alpha=None,
    epoch: int = 0,
    extra: Optional[Dict] = None,
):
    """Save training checkpoint. `optimizer_alpha` is optional (DrQ-v2 has
    no entropy temperature)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "agent": agent.state_dict(),
        "opt_actor": optimizer_actor.state_dict(),
        "opt_critic": optimizer_critic.state_dict(),
        "epoch": epoch,
    }
    if optimizer_alpha is not None:
        state["opt_alpha"] = optimizer_alpha.state_dict()
    if extra:
        state.update(extra)
    torch.save(state, path)


def load_checkpoint(
    path: str,
    agent,
    optimizer_actor=None,
    optimizer_critic=None,
    optimizer_alpha=None,
) -> Dict:
    """Load training checkpoint."""
    state = torch.load(path, map_location="cpu")
    agent.load_state_dict(state["agent"])
    if optimizer_actor and "opt_actor" in state:
        optimizer_actor.load_state_dict(state["opt_actor"])
    if optimizer_critic and "opt_critic" in state:
        optimizer_critic.load_state_dict(state["opt_critic"])
    if optimizer_alpha and "opt_alpha" in state:
        optimizer_alpha.load_state_dict(state["opt_alpha"])
    return state


# ========================================================================
# Logging
# ========================================================================
class MetricLogger:
    """Windowed-average metric logger that also keeps the full history.

    - `self.metrics[k]` is a capped deque for fast recent-window stats.
    - `self.history[k]` is an unbounded list used for save_json / save_xlsx
      so training curves aren't truncated by `window`.
    """

    def __init__(self, window: int = 100):
        self.window = window
        self.metrics = {}
        self.history: Dict[str, list] = {}

    def log(self, key: str, value: float):
        """Log a scalar value (goes into both the windowed deque and the
        full history)."""
        if key not in self.metrics:
            self.metrics[key] = deque(maxlen=self.window)
            self.history[key] = []
        self.metrics[key].append(value)
        self.history[key].append(float(value))

    def avg(self, key: str) -> float:
        """Return windowed average over the most recent `window` samples."""
        if key not in self.metrics or len(self.metrics[key]) == 0:
            return 0.0
        return np.mean(self.metrics[key])

    def dump(self) -> Dict[str, float]:
        """Return all windowed averages."""
        return {k: self.avg(k) for k in self.metrics}

    def save_json(self, path: str):
        """Save the FULL history (unbounded by the windowed deque) to JSON."""
        data = {k: list(v) for k, v in self.history.items()}
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def save_xlsx(self, path: str):
        """Save full history to an Excel workbook (one column per metric,
        padded to the longest series). Skipped silently if pandas/openpyxl
        aren't installed."""
        try:
            import pandas as pd
        except ImportError:
            return
        data = {k: list(v) for k, v in self.history.items()}
        if not data:
            return
        n = max(len(v) for v in data.values())
        for k, v in data.items():
            if len(v) < n:
                data[k] = v + [None] * (n - len(v))
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        df = pd.DataFrame(data)
        df.insert(0, "step", range(1, n + 1))
        df.to_excel(path, index=False, engine="openpyxl")


# ========================================================================
# Miscellaneous
# ========================================================================
def soft_update(source: torch.nn.Module, target: torch.nn.Module, tau: float):
    """Polyak averaging for target network update."""
    for sp, tp in zip(source.parameters(), target.parameters()):
        tp.data.copy_(tau * sp.data + (1.0 - tau) * tp.data)


def compute_target_entropy(act_dim: int) -> float:
    """Heuristic target entropy for SAC: -dim(A)."""
    return -float(act_dim)


def flatten_action(alpha: torch.Tensor, Phi1: torch.Tensor, Phi2: torch.Tensor) -> torch.Tensor:
    """Flatten (alpha, Phi1, Phi2) into a single vector."""
    batch = alpha.shape[0] if alpha.dim() > 0 else 1
    parts = [
        alpha.reshape(batch, -1),
        Phi1.reshape(batch, -1),
        Phi2.reshape(batch, -1),
    ]
    return torch.cat(parts, dim=-1)


# ========================================================================
# DrQ-v2 utilities (TruncatedNormal, schedule, n-step replay wrapper)
# ========================================================================
class TruncatedNormal(pyd.Normal):
    """Tanh-bounded Gaussian (DrQ-v2 style). Samples within [low, high] with
    gradient pass-through via straight-through clamp."""

    def __init__(self, loc, scale, low=-1.0, high=1.0, eps=1e-6):
        super().__init__(loc, scale, validate_args=False)
        self.low = low
        self.high = high
        self.eps = eps

    def _clamp(self, x):
        clamped_x = torch.clamp(x, self.low + self.eps, self.high - self.eps)
        return x - x.detach() + clamped_x.detach()

    def sample(self, clip=None, sample_shape=torch.Size()):
        shape = self._extended_shape(sample_shape)
        eps = _standard_normal(shape, dtype=self.loc.dtype, device=self.loc.device)
        eps = eps * self.scale
        if clip is not None:
            eps = torch.clamp(eps, -clip, clip)
        x = self.loc + eps
        return self._clamp(x)


def schedule(spec: str, step: int) -> float:
    """Linear schedule parser matching DrQ-v2 format `linear(init, final, duration)`.

    Returns init at step=0, final at step>=duration, linearly interpolated
    in between. A plain float string (e.g. "0.1") is treated as constant.
    """
    s = str(spec).strip()
    try:
        return float(s)
    except ValueError:
        pass
    m = re.match(r"linear\(\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*,\s*(\d+)\s*\)", s)
    if m is None:
        raise ValueError(f"Unrecognised schedule spec: {spec!r}")
    init, final, duration = float(m[1]), float(m[2]), int(m[3])
    mix = min(max(step / max(duration, 1), 0.0), 1.0)
    return (1.0 - mix) * init + mix * final


class NStepReplayBuffer:
    """N-step return wrapper around `ReplayBuffer`.

    Holds the last n transitions of the current episode in a FIFO window. As
    soon as the window reaches length n we flush its head into the underlying
    single-step buffer with:

        R       = Σ_{k=0..n-1} γ^k · r_{t+k}                 (n-step return)
        next_o  = window[-1].next_obs                        (state n steps ahead)
        done    = 0                                          (still bootstrapping)

    On episode termination, all remaining window entries are flushed with
    shorter horizons and `done=1`, so the target-Q computation downstream
    (`r + γ^n · (1-done) · min(Q1', Q2')`) collapses to just R for those
    trailing transitions.

    The constant bootstrap factor `γ ** n` is supplied by the caller at
    update time; that's correct for mid-episode samples and is masked away
    by done=1 for terminal samples.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        act_dim: int,
        n_step: int,
        gamma: float,
    ):
        self.buffer = ReplayBuffer(capacity, obs_dim, act_dim, extras_dim=0)
        self.n = int(n_step)
        self.gamma = float(gamma)
        # Plain deque (no maxlen) — we manage flushing explicitly so the
        # head is never silently evicted before its n-step return is built.
        self._window: deque = deque()

    def _flush_head(self, done_mask: float):
        """Compute n-step return from current window head and push it."""
        R = 0.0
        for k, (_, _, r_k, _, _) in enumerate(self._window):
            R += (self.gamma ** k) * r_k
        obs0, act0, _, _, _ = self._window[0]
        _, _, _, no_last, _ = self._window[-1]
        self.buffer.push(obs0, act0, R, no_last, done_mask)
        self._window.popleft()

    def push(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: float,
        next_obs: torch.Tensor,
        done: float,
    ):
        self._window.append((obs, action, float(reward), next_obs, float(done)))
        is_done = float(done) > 0.5

        # Mid-episode: once we have n transitions, flush the head with
        # done=0 (we're still bootstrapping from window[-1].next_obs).
        if not is_done and len(self._window) >= self.n:
            self._flush_head(done_mask=0.0)
            return

        # Episode boundary: drain the rest of the window. Each flushed entry
        # uses done=1 so the bootstrap term is masked out downstream.
        if is_done:
            while len(self._window) > 0:
                self._flush_head(done_mask=1.0)

    def sample(self, batch_size: int, device: torch.device):
        return self.buffer.sample(batch_size, device)

    def __len__(self):
        return len(self.buffer)

    def clear_episode(self):
        """Drop any in-flight window state (e.g. between training runs).
        Episodes themselves drain automatically on done=1."""
        self._window.clear()


# ========================================================================
# HER (Hindsight Experience Replay) buffer
# ========================================================================
# Obs-layout indices that depend on the desired goal (see env.obs_dim for
# the full spec). At HER relabel time, only these subvectors are rewritten;
# the rest (channel, semantic, orientation, history) is left untouched.
HER_OBS_DXYZ_NORM_IDX = (4, 5)             # ‖Δxyz_1‖, ‖Δxyz_2‖   (scalars)
HER_OBS_DXYZ_1_SLICE  = slice(8, 11)       # Δxyz_1 vector (3-d)
HER_OBS_DXYZ_2_SLICE  = slice(14, 17)      # Δxyz_2 vector (3-d)


class HERReplayBuffer:
    """Hindsight Experience Replay with 'future' relabel strategy.

    Stores entire episodes as stacked tensors in a deque, keeping
    `total_size ≤ capacity`. On `.sample()`, K out of every (K+1) samples
    have their `desired_goal` replaced with an `achieved_goal` drawn from a
    future step of the SAME episode; reward is recomputed from the new
    (achieved_next, desired_relabel) pair under the sparse rule
        r = 0  iff  ‖a−d‖₁ < tol AND ‖a−d‖₂ < tol;  else -1
    and the goal-conditioned subvectors of obs / next_obs are rewritten so
    the actor and critic see the relabeled goal consistently.

    Goal vector layout (6-d): [ee_xyz_1 (3), ee_xyz_2 (3)]. Position-only;
    orientation is not in the goal (matches FetchReach convention).

    Stored obs / next_obs are RAW (pre-normalisation) so HER can rewrite
    subvectors in their physical units. The caller passes a normaliser at
    sample time to produce the network-ready batch.
    """

    GOAL_DIM = 6                              # 3 (U1 xyz) + 3 (U2 xyz)

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        act_dim: int,
        k_relabel: int = 4,
        pos_tol: float = 0.05,
    ):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.k_relabel = int(k_relabel)
        self.pos_tol = float(pos_tol)
        # Probability of replacing the original desired goal with a future
        # achieved goal: K / (K+1) — so 1 / (K+1) samples keep the real goal.
        self._p_relabel = self.k_relabel / float(self.k_relabel + 1)

        # Per-episode storage: each entry is a dict of stacked tensors plus
        # achieved/desired arrays. `total_size` tracks transition count.
        self.episodes: deque = deque()
        self.total_size = 0
        # Buffer for the current (in-flight) episode.
        self._current_ep: list = []

    def push(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: float,
        next_obs: torch.Tensor,
        done: float,
        achieved_next: np.ndarray,        # (6,) — EE xyz after this step
        desired: np.ndarray,              # (6,) — per-episode target xyz
    ):
        """Append one transition to the in-flight episode. On `done=1`,
        the episode is flushed to the main deque."""
        self._current_ep.append({
            "obs":           obs.detach().cpu().squeeze(0).clone(),
            "action":        action.detach().cpu().squeeze(0).clone(),
            "reward":        float(reward),
            "next_obs":      next_obs.detach().cpu().squeeze(0).clone(),
            "done":          float(done),
            "achieved_next": np.asarray(achieved_next, dtype=np.float32).copy(),
            "desired":       np.asarray(desired,       dtype=np.float32).copy(),
        })
        if done > 0.5:
            self._flush_episode()

    def _flush_episode(self):
        T = len(self._current_ep)
        if T == 0:
            return
        ep = {
            "obs":           torch.stack([t["obs"]      for t in self._current_ep]),
            "action":        torch.stack([t["action"]   for t in self._current_ep]),
            "reward":        torch.tensor([t["reward"]  for t in self._current_ep], dtype=torch.float32),
            "next_obs":      torch.stack([t["next_obs"] for t in self._current_ep]),
            "done":          torch.tensor([t["done"]    for t in self._current_ep], dtype=torch.float32),
            "achieved_next": torch.from_numpy(np.stack([t["achieved_next"] for t in self._current_ep])),
            "desired":       torch.from_numpy(np.stack([t["desired"]       for t in self._current_ep])),
        }
        self.episodes.append(ep)
        self.total_size += T
        self._current_ep = []
        # Evict oldest episodes until we're under capacity.
        while self.total_size > self.capacity and len(self.episodes) > 1:
            evicted = self.episodes.popleft()
            self.total_size -= evicted["obs"].shape[0]

    def __len__(self):
        return self.total_size

    def sample(
        self,
        batch_size: int,
        device: torch.device,
        obs_normalizer=None,
    ):
        """Sample a batch with HER relabel applied. Returns the standard
        5-tuple (obs, action, reward, next_obs, done) with obs / next_obs
        ALREADY NORMALISED (if a normalizer is provided)."""
        if len(self.episodes) == 0:
            raise RuntimeError("HERReplayBuffer.sample called with no completed episodes.")

        # Sample (episode_idx, step_in_episode) uniformly weighted by ep length.
        ep_lens = np.array([ep["obs"].shape[0] for ep in self.episodes], dtype=np.int64)
        cum = np.cumsum(ep_lens)
        flat_idx = np.random.randint(0, cum[-1], size=batch_size)
        ep_idx = np.searchsorted(cum, flat_idx, side="right")
        step_in_ep = flat_idx - np.where(ep_idx > 0, cum[ep_idx - 1], 0)

        # Gather original fields.
        obs_b      = torch.empty(batch_size, self.obs_dim, dtype=torch.float32)
        next_obs_b = torch.empty(batch_size, self.obs_dim, dtype=torch.float32)
        action_b   = torch.empty(batch_size, self.act_dim, dtype=torch.float32)
        reward_b   = torch.empty(batch_size, dtype=torch.float32)
        done_b     = torch.empty(batch_size, dtype=torch.float32)
        achieved_b = torch.empty(batch_size, self.GOAL_DIM, dtype=torch.float32)
        desired_b  = torch.empty(batch_size, self.GOAL_DIM, dtype=torch.float32)
        for i in range(batch_size):
            ep = self.episodes[int(ep_idx[i])]
            s = int(step_in_ep[i])
            obs_b[i]      = ep["obs"][s]
            next_obs_b[i] = ep["next_obs"][s]
            action_b[i]   = ep["action"][s]
            reward_b[i]   = ep["reward"][s]
            done_b[i]     = ep["done"][s]
            achieved_b[i] = ep["achieved_next"][s]
            desired_b[i]  = ep["desired"][s]

        # Decide which transitions get relabeled. For relabeled ones, sample
        # a future step from the SAME episode and use its `achieved_next` as
        # the new desired goal. If the sampled transition is already at the
        # last step (no future), skip relabel for that one.
        relabel_mask = np.random.rand(batch_size) < self._p_relabel
        new_desired = desired_b.clone()
        for i in np.where(relabel_mask)[0]:
            ep = self.episodes[int(ep_idx[i])]
            s = int(step_in_ep[i])
            T = ep["obs"].shape[0]
            if s + 1 >= T:
                continue                     # no future to draw from
            f = np.random.randint(s + 1, T)  # future step (inclusive)
            new_desired[i] = ep["achieved_next"][f]

        # Recompute reward under the (possibly relabeled) desired goal.
        ach_1 = achieved_b[:, 0:3]; ach_2 = achieved_b[:, 3:6]
        des_1 = new_desired[:, 0:3]; des_2 = new_desired[:, 3:6]
        d1 = (ach_1 - des_1).norm(dim=1)
        d2 = (ach_2 - des_2).norm(dim=1)
        reached = (d1 < self.pos_tol) & (d2 < self.pos_tol)
        reward_b = torch.where(reached, torch.zeros_like(d1), -torch.ones_like(d1))

        # Rewrite the goal-conditioned subvectors of obs / next_obs so the
        # network sees the relabeled goal. obs reflects the pre-step EE
        # position (= achieved_next of the PREVIOUS step), next_obs reflects
        # the post-step position (= achieved_next of THIS step). We use the
        # achieved_next stored on each transition as the post-step EE for
        # next_obs and back-fill obs from the previous transition.
        for i in range(batch_size):
            ep = self.episodes[int(ep_idx[i])]
            s = int(step_in_ep[i])
            # next_obs reflects achieved_next[s] vs new_desired
            an = ep["achieved_next"][s].numpy()
            d_xyz_1_next = an[0:3] - new_desired[i, 0:3].numpy()
            d_xyz_2_next = an[3:6] - new_desired[i, 3:6].numpy()
            next_obs_b[i, HER_OBS_DXYZ_1_SLICE] = torch.from_numpy(d_xyz_1_next.astype(np.float32))
            next_obs_b[i, HER_OBS_DXYZ_2_SLICE] = torch.from_numpy(d_xyz_2_next.astype(np.float32))
            next_obs_b[i, HER_OBS_DXYZ_NORM_IDX[0]] = float(np.linalg.norm(d_xyz_1_next))
            next_obs_b[i, HER_OBS_DXYZ_NORM_IDX[1]] = float(np.linalg.norm(d_xyz_2_next))
            # obs reflects achieved_next[s-1] vs new_desired (or, at s=0,
            # an EE we don't have — fall back to the original obs Δxyz
            # shifted by (true_desired - new_desired)).
            if s > 0:
                ap = ep["achieved_next"][s - 1].numpy()
            else:
                # At step 0, achieved_at_t == achieved_at_t-1 doesn't exist.
                # Use obs's original Δxyz (true_desired - achieved) + shift:
                # achieved_at_t = obs's Δxyz + true_desired
                obs_dxyz_1 = ep["obs"][s, HER_OBS_DXYZ_1_SLICE].numpy()
                obs_dxyz_2 = ep["obs"][s, HER_OBS_DXYZ_2_SLICE].numpy()
                td = ep["desired"][s].numpy()
                ap = np.concatenate([obs_dxyz_1 + td[0:3], obs_dxyz_2 + td[3:6]])
            d_xyz_1 = ap[0:3] - new_desired[i, 0:3].numpy()
            d_xyz_2 = ap[3:6] - new_desired[i, 3:6].numpy()
            obs_b[i, HER_OBS_DXYZ_1_SLICE] = torch.from_numpy(d_xyz_1.astype(np.float32))
            obs_b[i, HER_OBS_DXYZ_2_SLICE] = torch.from_numpy(d_xyz_2.astype(np.float32))
            obs_b[i, HER_OBS_DXYZ_NORM_IDX[0]] = float(np.linalg.norm(d_xyz_1))
            obs_b[i, HER_OBS_DXYZ_NORM_IDX[1]] = float(np.linalg.norm(d_xyz_2))

        # Normalise (after HER rewrite, since the normaliser saw raw obs).
        if obs_normalizer is not None:
            obs_b      = obs_normalizer.normalize(obs_b)
            next_obs_b = obs_normalizer.normalize(next_obs_b)

        return (
            obs_b.to(device),
            action_b.to(device),
            reward_b.to(device),
            next_obs_b.to(device),
            done_b.to(device),
        )
