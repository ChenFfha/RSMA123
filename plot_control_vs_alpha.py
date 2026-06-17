"""
plot_control_vs_alpha.py -- Demonstrate the communication->control coupling.

For each power-splitting ratio alpha we compute the closed-form decode success
probabilities p_{s,i}(alpha) (Theorem 1) and then propagate the *stochastic
switched dynamics* of eq (28):

    x_i(t+1) = (A_i + B_i Phi_i) x_i(t) + w   w.p.  p_{s,i}     (control applied)
             =  A_i x_i(t)               + w   w.p.  1 - p_{s,i} (decode failed)

i.e. the RL/LQR gain Phi_i is *gated* by whether the semantic packet decoded.
Lower p_s => control dropped more often => the plant drifts open-loop => higher
steady-state tracking error and LQR cost. This is exactly the per-plant
Lyapunov coupling (eq 40, Theorem 2) that makes alpha a co-design knob.

We propagate the second-moment matrix Sigma_t = E[e_t e_t^T] (e = tracking
error) in closed form -- no Monte Carlo, no MuJoCo, no codec, no checkpoint:

    Sigma_{t+1} = p_s (A_cl Sigma A_cl^T) + (1-p_s)(A_ol Sigma A_ol^T) + Z

starting from an initial tracking offset Sigma_0 = x_ss x_ss^T, and accumulate
the expected LQR stage cost  E[c_t] = tr( (Q + p_s Phi^T R Phi) Sigma_t ).

Outputs (checkpoints/):
  - control_vs_alpha.png   3 panels: p_s, LQR cost J, RMS error vs alpha
  - control_vs_ps.png      the clean monotone p_s -> control-performance law
  - control_vs_alpha.xlsx  the underlying numbers
"""
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are

import config as cfg
from analytical import success_probabilities, feasible_alpha_range
from linearization import linearize_placeholder

OUT = os.path.join(os.path.dirname(__file__), "checkpoints")


def lqr_discrete(A, B, Q, R):
    """Discrete-time LQR gain Phi = -K (so u = Phi x) and DARE solution P."""
    S = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ S @ B, B.T @ S @ A)
    return -K, S


def propagate(A, B, Phi, Q, R, Z, x_ss, p_s, T=4000):
    """Iterate the second-moment recursion under Bernoulli(p_s) control gating.

    Returns (J_inf, rms_ss):
        J_inf  -- infinite-horizon expected LQR cost from offset x_ss
        rms_ss -- sqrt(tr(Sigma_ss)) steady-state RMS tracking error (noise floor)
    """
    A_cl = A + B @ Phi
    A_ol = A
    Qc = Q + p_s * (Phi.T @ R @ Phi)        # expected per-step stage-cost weight

    Sigma = np.outer(x_ss, x_ss)            # start from a tracking offset
    J = 0.0
    for _ in range(T):
        J += float(np.trace(Qc @ Sigma))
        Sigma = (p_s * (A_cl @ Sigma @ A_cl.T)
                 + (1.0 - p_s) * (A_ol @ Sigma @ A_ol.T)
                 + Z)
        if not np.isfinite(Sigma).all() or np.trace(Sigma) > 1e12:
            return np.inf, np.inf       # mean-square unstable at this p_s
    rms_ss = float(np.sqrt(max(np.trace(Sigma), 0.0)))
    return J, rms_ss


def main():
    os.makedirs(OUT, exist_ok=True)

    # ---- plant model (nominal linearization, no MuJoCo) ----
    A_np, B_np = linearize_placeholder(q=None, qdot=None)
    A = np.asarray(A_np, np.float64)
    B = np.asarray(B_np, np.float64)
    Phi1, _ = lqr_discrete(A, B, cfg.Q1_COST, cfg.R1_COST)
    Phi2, _ = lqr_discrete(A, B, cfg.Q2_COST, cfg.R2_COST)

    Z = (1e-3 ** 2) * np.eye(cfg.DX)        # process noise cov (env: randn*1e-3)
    # initial tracking offset: 0.2 rad joint-angle err, 0.5 rad/s velocity err
    x_ss = np.concatenate([0.2 * np.ones(cfg.DU), 0.5 * np.ones(cfg.DU)])

    # ---- alpha sweep ----
    a_th, a_bar = feasible_alpha_range()
    alphas = np.linspace(a_th + 1e-3, a_bar - 1e-3, 120)

    ps1 = np.zeros_like(alphas); ps2 = np.zeros_like(alphas)
    J1 = np.zeros_like(alphas);  J2 = np.zeros_like(alphas)
    rms1 = np.zeros_like(alphas); rms2 = np.zeros_like(alphas)

    for i, a in enumerate(alphas):
        p1, p2 = success_probabilities(torch.tensor(a, dtype=torch.float64))
        ps1[i], ps2[i] = float(p1), float(p2)
        J1[i], rms1[i] = propagate(A, B, Phi1, cfg.Q1_COST, cfg.R1_COST, Z, x_ss, ps1[i])
        J2[i], rms2[i] = propagate(A, B, Phi2, cfg.Q2_COST, cfg.R2_COST, Z, x_ss, ps2[i])

    a1_star = alphas[int(np.argmax(ps1))]   # interior maximiser of p_s1
    a_conv = 0.931                          # converged-policy alpha (last_episode_detail)

    # ============ Figure 1: everything vs alpha ============
    fig, ax = plt.subplots(3, 1, figsize=(8, 11), sharex=True)
    for a_ in ax:
        a_.axvline(a1_star, color="red", ls=":", lw=1.3, label=r"$\alpha_1^*$ (peak $p_{s,1}$)")
        a_.axvline(a_conv, color="green", ls="--", lw=1.3, label=r"converged $\alpha\approx0.93$")
        a_.grid(True, alpha=0.3)

    ax[0].plot(alphas, ps1, "r-", lw=2, label=r"$p_{s,1}(\alpha)$ (U1 precision)")
    ax[0].plot(alphas, ps2, "b-", lw=2, label=r"$p_{s,2}(\alpha)$ (U2 coarse)")
    ax[0].set_ylabel("decode success $p_s$")
    ax[0].set_title("Communication layer: decode success vs power split")
    ax[0].legend(fontsize=8, loc="best")

    ax[1].plot(alphas, J1, "r-", lw=2, label=r"$J_1$ (U1, $Q_1{=}10I$)")
    ax[1].plot(alphas, J2, "b-", lw=2, label=r"$J_2$ (U2, $Q_2{=}I$)")
    ax[1].set_ylabel("infinite-horizon LQR cost $J$")
    ax[1].set_yscale("log")
    ax[1].set_title("Control layer: LQR cost under stochastic decode gating (eq 28)")
    ax[1].legend(fontsize=8, loc="best")

    ax[2].plot(alphas, rms1, "r-", lw=2, label=r"RMS $\|e_1\|$ (U1)")
    ax[2].plot(alphas, rms2, "b-", lw=2, label=r"RMS $\|e_2\|$ (U2)")
    ax[2].set_ylabel(r"steady-state RMS tracking error")
    ax[2].set_xlabel(r"power-splitting ratio $\alpha$")
    ax[2].set_title("System error (noise-floor) vs power split")
    ax[2].legend(fontsize=8, loc="best")

    fig.tight_layout()
    p = os.path.join(OUT, "control_vs_alpha.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    print("saved", p)

    # ============ Figure 2: the clean p_s -> control law ============
    fig2, ax2 = plt.subplots(1, 2, figsize=(12, 5))
    o1 = np.argsort(ps1); o2 = np.argsort(ps2)
    ax2[0].plot(ps1[o1], J1[o1], "r.-", ms=4, label=r"$J_1(p_{s,1})$")
    ax2[0].plot(ps2[o2], J2[o2], "b.-", ms=4, label=r"$J_2(p_{s,2})$")
    ax2[0].set_xlabel(r"decode success $p_{s,i}$"); ax2[0].set_ylabel("LQR cost $J$")
    ax2[0].set_yscale("log"); ax2[0].grid(True, alpha=0.3); ax2[0].legend()
    ax2[0].set_title("Higher decode success -> lower control cost")

    ax2[1].plot(ps1[o1], rms1[o1], "r.-", ms=4, label=r"U1")
    ax2[1].plot(ps2[o2], rms2[o2], "b.-", ms=4, label=r"U2")
    ax2[1].set_xlabel(r"decode success $p_{s,i}$"); ax2[1].set_ylabel("RMS tracking error")
    ax2[1].grid(True, alpha=0.3); ax2[1].legend()
    ax2[1].set_title("Higher decode success -> lower system error")
    fig2.tight_layout()
    p2 = os.path.join(OUT, "control_vs_ps.png")
    fig2.savefig(p2, dpi=150); plt.close(fig2)
    print("saved", p2)

    # ---- dump numbers ----
    try:
        import pandas as pd
        pd.DataFrame({"alpha": alphas, "p_s1": ps1, "p_s2": ps2,
                      "J1": J1, "J2": J2, "rms_e1": rms1, "rms_e2": rms2}
                     ).to_excel(os.path.join(OUT, "control_vs_alpha.xlsx"), index=False)
        print("saved", os.path.join(OUT, "control_vs_alpha.xlsx"))
    except Exception as e:
        print("xlsx skip:", e)

    # ---- console summary ----
    print(f"\nfeasible alpha range = [{a_th:.4f}, {a_bar:.4f}]")
    print(f"p_s1 peak at alpha_1* = {a1_star:.4f}  (p_s1={ps1.max():.4f})")
    print(f"converged policy alpha ~ {a_conv:.3f}")
    j1_star = J1[int(np.argmax(ps1))]
    j1_conv = J1[int(np.argmin(np.abs(alphas - a_conv)))]
    print(f"U1 cost J1 at alpha_1*  = {j1_star:.2f}")
    print(f"U1 cost J1 at converged = {j1_conv:.2f}  "
          f"(ratio {j1_conv / j1_star:.2f}x worse if >1)")


if __name__ == "__main__":
    main()
