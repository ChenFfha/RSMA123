"""
channel_model.py -- Path loss, CSI model, Rayleigh fading, SINR expressions.

Equations referenced:
  (8)   CSI model: h = hat_h + tilde_h_e
  (9)   MMSE estimation variances (normalised: Ω̂_i + Ω_{i,e} = 1)
  (13)  SINR phase 1   gamma_{1,1}
  (14)  SINR phase 2   gamma_2
  (15)  SINR phase 3   gamma_{1,2}
  (61)  3GPP InF-SL path loss

SINR formulas use cfg.P_i which is the *effective received* transmit power
P_tx · β_i -- path loss is absorbed into P_i so the normalised Ω̂_i and the
SINRs remain physically consistent (see config.py).
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple

import config as cfg


# ========================================================================
# Path loss  (eq 61)
# ========================================================================
def path_loss_db(d_m: float) -> float:
    """3GPP InF-SL path loss in dB."""
    return 31.84 + 21.50 * np.log10(d_m) + 19.00 * np.log10(cfg.FC_GHZ)


# ========================================================================
# Channel sampling (Rayleigh block fading)
# ========================================================================
def sample_rayleigh_channel(
    omega_hat: float,
    batch: int = 1,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Sample hat{h}_i ~ CN(0, hat{Omega}_i).
    Returns complex tensor of shape (batch,).
    """
    std = np.sqrt(omega_hat / 2.0)
    real = torch.randn(batch, device=device) * std
    imag = torch.randn(batch, device=device) * std
    return torch.complex(real, imag)


def sample_channel_pair(
    batch: int = 1,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (hat_h1, hat_h2), each of shape (batch,)."""
    h1 = sample_rayleigh_channel(cfg.OMEGA1_HAT, batch, device)
    h2 = sample_rayleigh_channel(cfg.OMEGA2_HAT, batch, device)
    return h1, h2


def channel_gain(h_hat: torch.Tensor) -> torch.Tensor:
    """X = |hat_h|^2."""
    return h_hat.real ** 2 + h_hat.imag ** 2


# ========================================================================
# SINR expressions  (eqs 13-15)
# ========================================================================
def sinr_phase1(
    alpha: torch.Tensor,
    X: torch.Tensor,
    Y: torch.Tensor,
) -> torch.Tensor:
    """
    gamma_{1,1} -- Phase 1 (sub-stream 1 of U1).    (eq 13)
    C11 = P1*Omega_{1,e} + P2*Omega_{2,e} + sigma^2
    """
    C11 = cfg.P1 * cfg.OMEGA1_E + cfg.P2 * cfg.OMEGA2_E + cfg.SIGMA2_W
    num = alpha * cfg.P1 * X
    den = (1.0 - alpha) * cfg.P1 * X + cfg.P2 * Y + C11
    return num / den


def sinr_phase2(
    alpha: torch.Tensor,
    X: torch.Tensor,
    Y: torch.Tensor,
) -> torch.Tensor:
    """
    gamma_2 -- Phase 2 (stream of U2).  (eq 14)
    eta_1 = 1 - (1-kappa1)*alpha
    """
    eta1 = 1.0 - (1.0 - cfg.KAPPA1) * alpha
    num = cfg.P2 * Y
    den = (eta1 * cfg.P1 * (X + cfg.OMEGA1_E)
           + cfg.P2 * cfg.OMEGA2_E + cfg.SIGMA2_W)
    return num / den


def sinr_phase3(
    alpha: torch.Tensor,
    X: torch.Tensor,
    Y: torch.Tensor,
) -> torch.Tensor:
    """
    gamma_{1,2} -- Phase 3 (sub-stream 2 of U1).  (eq 15)
    eta_1 = 1 - (1-kappa1)*alpha
    """
    eta1 = 1.0 - (1.0 - cfg.KAPPA1) * alpha
    num = (1.0 - alpha) * cfg.P1 * X
    den = (cfg.KAPPA1 * alpha * cfg.P1 * X
           + cfg.KAPPA2 * cfg.P2 * (Y + cfg.OMEGA2_E)
           + eta1 * cfg.P1 * cfg.OMEGA1_E
           + cfg.SIGMA2_W)
    return num / den


# ========================================================================
# Semantic similarity  (eq 16)
# ========================================================================
def semantic_similarity(gamma_linear: torch.Tensor,
                        stream: str = "2") -> torch.Tensor:
    """
    epsilon(gamma) = A1 + (A2 - A1) * exp(-B * exp(-C * gamma_dB))   (eq 16)

    Gompertz form -- asymmetric S (fast rise, slow saturation) that
    matches the measured eps(gamma) curve on Theia features better than
    the symmetric logistic. Three fits, one per sub-stream ("11", "12",
    "2"). Per Eq (16) "single fidelity function per sub-stream suffices"
    -- ref and diff modes share the same curve because PowerNorm
    equalises channel statistics, and the ref/diff difference is
    absorbed entirely by I_k(t) in Eq (12), not by epsilon.
    """
    p = cfg.EPSILON_PARAMS[stream]
    gamma_db = 10.0 * torch.log10(gamma_linear.clamp(min=1e-10))
    gamma_db = gamma_db.clamp(-40.0, 80.0)
    return p["A1"] + (p["A2"] - p["A1"]) * torch.exp(
        -p["B"] * torch.exp(-p["C"] * gamma_db)
    )


# ========================================================================
# Per-slot semantic information  I_k(t) = H(FM_k(t))          (eq 12)
# ========================================================================
# 2D joint-histogram entropy over (activation m, neighborhood-mean n) pairs.
# For each channel c of a sub-stream's token map (H, W), we form H*W (m, n)
# pairs, bin them, and take the Shannon entropy of the normalised histogram.
# The final I_k is the MEAN over the channels that belong to sub-stream k
# (s11 -> top_idx, s12 -> bot_idx, s2 -> all Q). We deliberately drop the
# additivity identity I_{1,1}+I_{1,2}=I_1 in favour of comparable per-channel
# scale (useful for RL reward balance).
#
# Six calibrated edge sets: (s11, s12, s2) x (ref, diff). Each set stores
# quantile edges for BOTH axes: `m` (activations) and `n` (neighborhood
# means). Calibrated once offline via `init_I_estimator_all` on Stage-1
# token tensors of shape (N, H, W, Q) and held fixed at runtime.
_I_BIN_EDGES: Dict[str, Dict[str, torch.Tensor]] = {}          # canonical (CPU)
# Device-resident cache so `compute_I_per_slot` avoids a per-call H2D copy of
# the (tiny) edges — profiler showed this copy dominating per-slot latency.
_I_BIN_EDGES_DEV: Dict[
    Tuple[str, torch.device], Dict[str, torch.Tensor],
] = {}
_I_MISSING_WARNED: set = set()


def _edges_on(name: str, device: torch.device):
    """Return bin edges for `name` materialised on `device`, cached."""
    key = (name, device)
    hit = _I_BIN_EDGES_DEV.get(key)
    if hit is not None:
        return hit
    src = _I_BIN_EDGES.get(name)
    if src is None:
        return None
    mat = {k: v.to(device, non_blocking=True) for k, v in src.items()}
    _I_BIN_EDGES_DEV[key] = mat
    return mat


def _invalidate_device_cache() -> None:
    _I_BIN_EDGES_DEV.clear()

# Guard torch.quantile (CPU max ~2^24 elements); subsample generously below.
_QUANTILE_MAX = 2 ** 22


def _neighborhood_mean(
    tokens: torch.Tensor,
    neighborhood_size: int = cfg.I_NEIGHBORHOOD,
) -> torch.Tensor:
    """Per-channel k×k mean with reflect padding.

    Args:
        tokens: (B, H, W, C)
    Returns:
        (B, H, W, C) — same shape, averaged over the k×k neighborhood
        around each spatial position.
    """
    B, H, W, C = tokens.shape
    x = tokens.permute(0, 3, 1, 2).contiguous()        # (B, C, H, W)
    pad = neighborhood_size // 2
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    x_neigh = F.avg_pool2d(x_pad, kernel_size=neighborhood_size, stride=1)
    return x_neigh.permute(0, 2, 3, 1).contiguous()    # (B, H, W, C)


def _subsample(t: torch.Tensor, max_n: int = _QUANTILE_MAX) -> torch.Tensor:
    """Random subsample so torch.quantile stays within its CPU cap."""
    n = t.numel()
    if n <= max_n:
        return t
    idx = torch.randint(0, n, (max_n,), device=t.device)
    return t.flatten()[idx]


def _register_2d_edges(
    name: str,
    samples: torch.Tensor,
    n_bins: int,
    neighborhood_size: int,
) -> None:
    """Compute quantile edges for both axes of the (m, n) histogram.

    Args:
        name: distribution key, e.g. "s11_ref", "s2_diff".
        samples: (N, H, W, C) Stage-1 token-map samples (or their Δ).
        n_bins: bins per axis (total cells = n_bins^2).
        neighborhood_size: spatial kernel for the n-axis.
    """
    # Empty sub-stream (Q2=0 from degenerate splitter). Register a sentinel so
    # `compute_I_per_slot` can still look up the name; its C=0 guard returns 0
    # regardless of the edges.
    if samples.shape[-1] == 0:
        sentinel = torch.tensor([float("-inf"), 0.0, float("inf")])
        _I_BIN_EDGES[name] = {"m": sentinel.clone(), "n": sentinel.clone()}
        return

    samples = samples.detach().float()
    n_vals_map = _neighborhood_mean(samples, neighborhood_size)
    m_vals = _subsample(samples.flatten())
    n_vals = _subsample(n_vals_map.flatten())

    qs = torch.linspace(0.0, 1.0, n_bins + 1, device=m_vals.device)
    m_edges = torch.quantile(m_vals, qs)
    n_edges = torch.quantile(n_vals, qs)

    def _finalise(edges: torch.Tensor) -> torch.Tensor:
        edges = torch.unique(edges)                     # strict monotonicity
        edges[0] = float("-inf")
        edges[-1] = float("+inf")
        return edges.cpu()

    _I_BIN_EDGES[name] = {"m": _finalise(m_edges), "n": _finalise(n_edges)}


def init_I_estimator_all(
    tokens_1: torch.Tensor,
    tokens_2: torch.Tensor,
    top_idx: torch.Tensor,
    bot_idx: torch.Tensor,
    n_bins: int = cfg.I_N_BINS,
    neighborhood_size: int = cfg.I_NEIGHBORHOOD,
) -> None:
    """Calibrate all 6 (m_edges, n_edges) pairs from Stage-1 token tensors.

    Args:
        tokens_1: (N, H, W, Q) plant-1 Theia tokens, episode-contiguous so
            Δtokens = tokens_1[1:] - tokens_1[:-1] is meaningful.
        tokens_2: (N, H, W, Q) plant-2 tokens, same convention.
        top_idx / bot_idx: sub-stream channel indices; s11 tokens live on
            tokens_1[..., top_idx], s12 tokens on tokens_1[..., bot_idx].
        n_bins: bins per axis for the 2D histogram.
        neighborhood_size: spatial kernel for the n axis.
    """
    assert tokens_1.dim() == 4 and tokens_2.dim() == 4, (
        "init_I_estimator_all now expects 4-D tensors (N, H, W, Q); "
        "the flat (N, Q) interface was removed when switching to 2D entropy."
    )
    top_idx = top_idx.to(tokens_1.device)
    bot_idx = bot_idx.to(tokens_1.device)

    s11_ref = tokens_1[..., top_idx]
    s12_ref = tokens_1[..., bot_idx]
    s2_ref = tokens_2

    s11_diff = s11_ref[1:] - s11_ref[:-1]
    s12_diff = s12_ref[1:] - s12_ref[:-1]
    s2_diff = s2_ref[1:] - s2_ref[:-1]

    _register_2d_edges("s11_ref",  s11_ref,  n_bins, neighborhood_size)
    _register_2d_edges("s11_diff", s11_diff, n_bins, neighborhood_size)
    _register_2d_edges("s12_ref",  s12_ref,  n_bins, neighborhood_size)
    _register_2d_edges("s12_diff", s12_diff, n_bins, neighborhood_size)
    _register_2d_edges("s2_ref",   s2_ref,   n_bins, neighborhood_size)
    _register_2d_edges("s2_diff",  s2_diff,  n_bins, neighborhood_size)
    _invalidate_device_cache()


def get_I_bin_edges() -> Dict[str, Dict[str, torch.Tensor]]:
    """Return the currently registered edges (for serialisation)."""
    return {k: {ax: e.clone() for ax, e in v.items()} for k, v in _I_BIN_EDGES.items()}


def set_I_bin_edges(edges: Dict[str, Dict[str, torch.Tensor]]) -> None:
    """Directly register pre-computed edges (skips re-calibration)."""
    _I_BIN_EDGES.clear()
    for k, v in edges.items():
        _I_BIN_EDGES[k] = {ax: e.detach().clone() for ax, e in v.items()}
    _invalidate_device_cache()


def compute_I_per_slot(
    tokens: torch.Tensor,
    name: str,
    n_bins: int = cfg.I_N_BINS,
    neighborhood_size: int = cfg.I_NEIGHBORHOOD,
) -> torch.Tensor:
    """2D joint-histogram entropy (eq 12) averaged over channels.

    Args:
        tokens: (H, W, C) or (B, H, W, C) token map for ONE sub-stream.
            Caller slices channels upstream; e.g. pass
            tokens_1[..., top_idx] for s11, tokens_2 for s2. In diff mode
            pass Δtokens = tokens(t) - tokens(t-1).
        name: key registered via `init_I_estimator_all`, e.g. "s11_ref".
        n_bins / neighborhood_size: used only in the degenerate fallback.
    Returns:
        scalar (for 3-D input) or (B,) tensor — mean 2D entropy in bits,
        upper-bounded by log2(n_bins**2) = 2*log2(n_bins).
    """
    if tokens.dim() == 3:
        tokens = tokens.unsqueeze(0)
        was_3d = True
    else:
        was_3d = False
    B, H, W, C = tokens.shape

    # Empty channel subset (e.g. Q2=0 degenerate splitter): I is trivially 0.
    if C == 0:
        I_zero = torch.zeros(B, device=tokens.device, dtype=tokens.dtype)
        return I_zero.squeeze(0) if was_3d else I_zero

    edges = _edges_on(name, tokens.device)
    if edges is None:
        if name not in _I_MISSING_WARNED:
            import warnings
            warnings.warn(
                f"compute_I_per_slot: no bin edges registered for '{name}'; "
                "falling back to per-frame quantile bins (entropy ≈ "
                "2*log2(n_bins), near-independent of content). "
                "Call init_I_estimator_all(tokens_1, tokens_2, ...) at env "
                "init with Stage-1 data to fix.",
                stacklevel=2,
            )
            _I_MISSING_WARNED.add(name)
        qs = torch.linspace(0.0, 1.0, n_bins + 1, device=tokens.device)
        flat = tokens.detach().flatten()
        flat = _subsample(flat)
        m_edges = torch.unique(torch.quantile(flat, qs))
        neigh_flat = _neighborhood_mean(tokens.detach(), neighborhood_size).flatten()
        neigh_flat = _subsample(neigh_flat)
        n_edges = torch.unique(torch.quantile(neigh_flat, qs))
        m_edges[0] = n_edges[0] = float("-inf")
        m_edges[-1] = n_edges[-1] = float("inf")
    else:
        m_edges = edges["m"]
        n_edges = edges["n"]

    Nm = m_edges.numel() - 1
    Nn = n_edges.numel() - 1
    total_cells = Nm * Nn

    n_map = _neighborhood_mean(tokens, neighborhood_size)

    m_idx = torch.bucketize(tokens, m_edges, right=False).clamp_(1, Nm) - 1
    n_idx = torch.bucketize(n_map, n_edges, right=False).clamp_(1, Nn) - 1

    # Flatten spatial dims → (B, C, HW).
    m_idx = m_idx.permute(0, 3, 1, 2).reshape(B, C, H * W)
    n_idx = n_idx.permute(0, 3, 1, 2).reshape(B, C, H * W)
    flat_idx = (m_idx * Nn + n_idx).long()

    hist = torch.zeros(B, C, total_cells, device=tokens.device, dtype=torch.float32)
    ones = torch.ones_like(flat_idx, dtype=torch.float32)
    hist.scatter_add_(2, flat_idx, ones)

    P = hist / float(H * W)
    # Mask zeros to avoid log(0) without branching.
    safe_P = P.clamp_min(1e-20)
    H_per_ch = -(P * torch.log2(safe_P)).sum(dim=2)     # (B, C)
    I_vals = H_per_ch.mean(dim=1)                       # (B,)

    return I_vals.squeeze(0) if was_3d else I_vals


class SemanticInfoEMA:
    """Exponential moving average smoother over per-slot I(t) so that the
    semantic rate R_k(t) doesn't jitter from mini-slot entropy noise.
    Per-plant state: one instance per plant."""

    def __init__(self, alpha: float = 0.1, init: float = None):
        self.alpha = alpha
        self.value = init       # None until first update

    def reset(self, init: float = None) -> None:
        self.value = init

    def update(self, I_t) -> torch.Tensor:
        I_t_val = I_t.detach() if torch.is_tensor(I_t) else torch.tensor(float(I_t))
        if self.value is None:
            self.value = I_t_val
        else:
            self.value = (1.0 - self.alpha) * self.value + self.alpha * I_t_val
        return self.value
