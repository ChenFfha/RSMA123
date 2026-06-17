"""
analytical.py -- Closed-form analytical modules (differentiable via PyTorch).

Implements:
  * Feasible alpha range          (eqs 28-30)
  * SINR-threshold coefficients   (eqs 61-63)
  * Joint success probabilities   (Theorem 1, eqs 33-34)
  * Stability threshold zeta*     (eq 38)
  * Semantic rate R_k             (eq 20)
  * Logistic epsilon(gamma)       (eq 16)
"""

import torch
import numpy as np
from typing import Tuple

import config as cfg


# ========================================================================
# Feasible alpha range  (eqs 28-30)
# ========================================================================
def feasible_alpha_range() -> Tuple[float, float]:
    """
    Returns (alpha_th, alpha_bar).
    alpha_th  from eq 28:  gamma_th*(1+gamma_th) / [(1+gamma_th) + gamma_th^2*(1-kappa1)]
    alpha_max from eq 29:  1 / (1 + gamma_th*kappa1)
    alpha_c   from eq 30:  (1 + kappa2*gamma_th) / (1 + kappa2 + gamma_th*(kappa1+kappa2))
    alpha_bar = min(alpha_max, alpha_c)
    """
    gt = cfg.GAMMA_TH
    k1 = cfg.KAPPA1
    k2 = cfg.KAPPA2

    alpha_th = gt * (1.0 + gt) / ((1.0 + gt) + gt ** 2 * (1.0 - k1))
    alpha_max = 1.0 / (1.0 + gt * k1)
    alpha_c = (1.0 + k2 * gt) / (1.0 + k2 + gt * (k1 + k2))
    alpha_bar = min(alpha_max, alpha_c)
    return float(alpha_th), float(alpha_bar)


# ========================================================================
# SINR-threshold coefficients  (eqs 61-63)
# ========================================================================
def _sinr_coefficients(alpha: torch.Tensor):
    """
    Compute (a1,b1), (a2,b2), (a3,b3) from eqs 61-63.

    D1 = alpha*(1+gamma_th) - gamma_th
    eta1 = 1 - (1-kappa1)*alpha
    D3 = (1-alpha) - gamma_th*kappa1*alpha
    C11 = P1*Omega1e + P2*Omega2e + sigma^2
    C2  = eta1*P1*Omega1e + P2*Omega2e + sigma^2
    C12 = eta1*P1*Omega1e + kappa2*P2*Omega2e + sigma^2
    """
    gt = cfg.GAMMA_TH
    k1, k2 = cfg.KAPPA1, cfg.KAPPA2
    P1, P2 = cfg.P1, cfg.P2
    O1e, O2e = cfg.OMEGA1_E, cfg.OMEGA2_E
    s2 = cfg.SIGMA2_W

    D1 = alpha * (1.0 + gt) - gt
    eta1 = 1.0 - (1.0 - k1) * alpha
    D3 = (1.0 - alpha) - gt * k1 * alpha

    C11 = P1 * O1e + P2 * O2e + s2
    C2 = eta1 * P1 * O1e + P2 * O2e + s2
    C12 = eta1 * P1 * O1e + k2 * P2 * O2e + s2

    # eq 61
    a1 = gt * P2 / (P1 * D1)
    b1 = gt * C11 / (P1 * D1)
    # eq 62
    a2 = gt * eta1 * P1 / P2
    b2 = gt * C2 / P2
    # eq 63
    a3 = gt * k2 * P2 / (P1 * D3)
    b3 = gt * C12 / (P1 * D3)

    return a1, b1, a2, b2, a3, b3, eta1, D1, D3


# ========================================================================
# Joint success probabilities (Theorem 1)
# ========================================================================
def success_probabilities(alpha: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute p_{s,1}(alpha) and p_{s,2}(alpha) from Theorem 1  (eqs 33-34).

    Returns:
        (p_s1, p_s2) -- both differentiable w.r.t. alpha.
    """
    lam1 = cfg.LAMBDA1
    lam2 = cfg.LAMBDA2

    a1, b1, a2, b2, a3, b3, _, _, _ = _sinr_coefficients(alpha)

    # Auxiliary rates  (eq 32)
    mu1 = a1 * lam1 + lam2
    mu2 = lam1 / a2 + lam2
    mu3 = a3 * lam1 + lam2

    # y_0 for p_{s,2}  (below eq 33)
    y0 = (a2 * b1 + b2) / (1.0 - a1 * a2)

    # ---- p_{s,2}  (eq 33) ----
    p_s2 = (lam2 / mu1) * torch.exp(-lam1 * b1 - mu1 * y0) \
         - (lam2 / mu2) * torch.exp(lam1 * b2 / a2 - mu2 * y0)

    # ---- p_{s,1}  (eq 34) ----
    # y_0^{(B)} for E3  (eq in appendix)
    y0_B = (a2 * b3 + b2) / (1.0 - a3 * a2)
    # tilde_y0 = max(y0, y0_B). The earlier smooth-max
    #     logaddexp(β y0, β y0_B)/β
    # silently breaks here because Ω̂_i ≈ 1e-6 gives y0, y0_B ≈ 1e-13;
    # β·y0 ≈ 5e-12 ≈ 0, so logaddexp(0,0)/β = log(2)/β ≈ 1e-2 ≫ y0.
    # This inflates ỹ0 by ~11 orders of magnitude and crushes p_{s,1}→0
    # even when MC gives ~0.5. Use torch.maximum (piecewise-linear, exact,
    # subdifferentiable almost everywhere) instead.
    ytilde0 = torch.maximum(y0, y0_B)

    # Crossover y_c = (b3 - b1) / (a1 - a3). The +1e-12 offset was
    # numerically fine but the original formula needs a signed guard: near
    # α_c we have a1 → a3 from above (positive side), so we clamp the
    # denominator to be strictly positive.
    y_c = (b3 - b1) / torch.clamp(a1 - a3, min=1e-12)

    p_s1 = (
        (lam2 / mu3) * (torch.exp(-lam1 * b3 - mu3 * ytilde0)
                        - torch.exp(-lam1 * b3 - mu3 * y_c))
        + (lam2 / mu1) * torch.exp(-lam1 * b1 - mu1 * y_c)
        - (lam2 / mu2) * torch.exp(lam1 * b2 / a2 - mu2 * ytilde0)
    )

    # Clamp to [0, 1]
    p_s1 = torch.clamp(p_s1, min=0.0, max=1.0)
    p_s2 = torch.clamp(p_s2, min=0.0, max=1.0)

    return p_s1, p_s2


# ========================================================================
# Stability threshold  zeta_i*(t)   (eq 38)
# ========================================================================
def stability_threshold(
    A_t: torch.Tensor,
    B_t: torch.Tensor,
    Phi: torch.Tensor,
    P_lyap: torch.Tensor,
    rho: float = cfg.RHO_1,
) -> torch.Tensor:
    """
    zeta_i* = lambda_max(M_ol - rho*P, M_ol - M_cl)    (eq 38)

    where:
      M_cl = (A + B*Phi)^T P (A + B*Phi)
      M_ol = A^T P A

    Uses scipy-based generalized eigenvalue for now; wraps in torch
    with detach for the eigenvalue but keeps Phi in the computation graph
    for gradient flow through M_cl.

    Args:
        A_t:  (Dx, Dx) or (batch, Dx, Dx)
        B_t:  (Dx, Du) or (batch, Dx, Du)
        Phi:  (Du, Dx) or (batch, Du, Dx)
        P_lyap: (Dx, Dx)
        rho: convergence rate

    Returns:
        zeta_star: scalar or (batch,)
    """
    single = A_t.dim() == 2
    if single:
        A_t = A_t.unsqueeze(0)
        B_t = B_t.unsqueeze(0)
        Phi = Phi.unsqueeze(0)

    batch = A_t.shape[0]
    Dx = A_t.shape[1]
    P = P_lyap.unsqueeze(0).expand(batch, Dx, Dx)

    # Closed-loop:  A_cl = A + B @ Phi
    A_cl = A_t + torch.bmm(B_t, Phi)

    # M_cl = A_cl^T P A_cl
    M_cl = torch.bmm(torch.bmm(A_cl.transpose(1, 2), P), A_cl)
    # M_ol = A^T P A
    M_ol = torch.bmm(torch.bmm(A_t.transpose(1, 2), P), A_t)

    # Numerator matrix:  N = M_ol - rho * P
    N = M_ol - rho * P
    # Denominator matrix: D = M_ol - M_cl  (should be PSD if Phi stabilising)
    D_mat = M_ol - M_cl

    # Generalized eigenvalue via torch.linalg.eig on D_mat^{-1} N.
    # D_mat is often near-singular early in RL (Phi close to 0 -> A_cl ≈ A_ol
    # -> M_cl ≈ M_ol). Regularise with a scale-aware ridge: 1e-4 * ||D||_F,
    # floored at 1e-6 so the eigenvalue problem stays well-conditioned even
    # before the policy learns any stabilising gain. Clamp the result to the
    # physical range [0, 1] (probability lower bound) so NaN/inf from a
    # still-singular pencil don't propagate into the reward.
    eye = torch.eye(Dx, device=A_t.device, dtype=A_t.dtype).unsqueeze(0)
    d_scale = torch.linalg.matrix_norm(D_mat, ord="fro").clamp(min=1.0)       # (batch,)
    ridge = (1e-4 * d_scale).clamp(min=1e-6).view(-1, 1, 1) * eye
    D_reg = D_mat + ridge

    # Solve generalized eigenvalue problem: N v = zeta D v  <=>  D^{-1} N v = zeta v
    try:
        D_inv = torch.linalg.inv(D_reg)
        M_eig = torch.bmm(D_inv, N)
        eigvals = torch.linalg.eigvals(M_eig)                                  # complex
        real_eigvals = eigvals.real
        zeta_star = real_eigvals.max(dim=-1).values
    except (torch.linalg.LinAlgError, RuntimeError):
        # Fallback: treat as fully-constrained (requires perfect channel).
        zeta_star = torch.ones(batch, device=A_t.device, dtype=A_t.dtype)

    # NaN/inf guard + physical clamp to [0, 1] (p_s is a probability).
    zeta_star = torch.nan_to_num(zeta_star, nan=1.0, posinf=1.0, neginf=0.0)
    zeta_star = zeta_star.clamp(min=0.0, max=1.0)

    if single:
        zeta_star = zeta_star.squeeze(0)
    return zeta_star


# ========================================================================
# Semantic similarity epsilon(gamma)   (eq 16)
# ========================================================================
def epsilon_gamma(gamma: torch.Tensor, stream: str = "2") -> torch.Tensor:
    """Per-stream Gompertz fit of semantic similarity  (eq 16).

    epsilon(gamma_dB) = A1 + (A2 - A1) * exp(-B * exp(-C * gamma_dB))

    `gamma` is in LINEAR units here; we convert to dB inside so callers can
    share the same SINR tensor used by success_probabilities. `stream` is
    one of {"11", "12", "2"} and indexes cfg.EPSILON_PARAMS.
    """
    p = cfg.EPSILON_PARAMS[stream]
    # Clamp γ_dB to a safe range BEFORE the double-exponential.
    # Reason: at γ_dB ≪ 0, u := exp(-C·γ_dB) → ∞ and exp(-B·u) → 0, so
    # the forward is fine but the gradient chain produces 0·∞ = NaN
    # (via d/dγ·log10 = 10/(γ·ln10) → ∞ while d/dγ_dB·ε → 0 finite·0).
    # Clamping γ_dB to [-40, 80] saturates the curve at its endpoints
    # without changing useful training signal (ε(-40dB) ≈ A1, ε(80dB) ≈ A2).
    gamma_db = 10.0 * torch.log10(gamma.clamp(min=1e-10))
    gamma_db = gamma_db.clamp(-40.0, 80.0)
    return p["A1"] + (p["A2"] - p["A1"]) * torch.exp(
        -p["B"] * torch.exp(-p["C"] * gamma_db)
    )


# ========================================================================
# Semantic rate R_k   (eq 20)
# ========================================================================
def semantic_rate(
    gamma: torch.Tensor,
    I_k,
    stream: str = "2",
) -> torch.Tensor:
    """
    R_k = B * I_k(t) * epsilon_stream(gamma_k) / L_max        (eq 20, online I)

    `stream` must match the RSMA sub-stream whose epsilon(gamma) was fit,
    i.e. "11", "12", or "2". I_k is the per-slot semantic information
    (bits) from channel_model.compute_I_per_slot.
    """
    eps = epsilon_gamma(gamma, stream=stream)
    I_k_t = I_k if torch.is_tensor(I_k) else torch.tensor(float(I_k))
    return cfg.B_HZ * I_k_t * eps / cfg.L_MAX
