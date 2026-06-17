"""
plot_ps_vs_uTu.py -- Inverse visualization of the per-plant stability
constraint (eq 41):

    p_{s,i}  >=  zeta_i*(Phi_i)                      (worst-case form, eq 42)

We invert the relation: given a probability budget p_{s,i} in [0, 1], what is
the maximum control-effort scale u_i^T u_i = x_ss^T Phi_i^T Phi_i x_ss such
that zeta_i*(Phi_i) <= p_{s,i} still holds? We parametrise Phi_i = c * Phi_0_i
where Phi_0_i is the discrete-time LQR baseline (Q_i, R_i from Table I) and
sweep the scalar c. zeta_i*(c) is U-shaped in c (under-control on the left,
over-aggressive on the right). For each p_{s,i} on a grid we read off the
feasibility window [c_min, c_max] and report u_i^T u_i = c_max^2 * ||Phi_0
x_ss||^2 (the upper budget on |u|) -- a single scalar summarising "how
aggressive Phi_i is allowed to be at this reliability level".

Two panels (one per plant):
  - x-axis:  p_{s,i}  in [0, 1].
  - y-axis:  max u_i^T u_i  (Phi aggressiveness budget).
  - Marker:  the operating point p_{s,i}(alpha_1*), where alpha_1* is the
             interior maximizer of p_{s,1}(alpha) under the imperfect-SIC
             setting of Table I.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are, eigvals

import config as cfg
from linearization import linearize_placeholder
from plot_ps_vs_alpha import closed_form_ps, feasible_range


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def lqr_discrete(A, B, Q, R):
    """Discrete-time LQR gain Phi = -K and its DARE solution P.

    Returns (Phi, P_dare). Using P_dare as the Lyapunov matrix guarantees
    that M_ol - M_cl is PSD at the LQR baseline (c = 1), so the generalised
    eigenvalue in eq 42 is finite and physically meaningful there.
    """
    S = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ S @ B, B.T @ S @ A)
    return -K, S


def rhs_at_x(A, B, Phi, P, rho, x):
    """Per-x stability lower bound on p_{s,i}, eq (41):

        RHS(x) = x^T (M_ol - rho P) x  /  x^T (M_ol - M_cl) x

    This is the right-hand side of (41) evaluated at a fixed steady-state
    direction x (instead of taking the sup-over-x worst case in eq 42,
    which is +inf whenever D = M_ol - M_cl is rank-deficient -- a property
    of any underactuated system B in R^{Dx x Du < Dx}).
    """
    A_cl = A + B @ Phi
    M_cl = A_cl.T @ P @ A_cl
    M_ol = A.T @ P @ A
    num = float(x @ (M_ol - rho * P) @ x)
    den = float(x @ (M_ol - M_cl) @ x)
    if den <= 1e-15:
        return np.inf
    return num / den


def find_alpha_star_ps1():
    """Interior maximizer of p_{s,1}(alpha) on (alpha_th, alpha_bar)."""
    alpha_th, alpha_bar, _, _ = feasible_range()
    alphas = np.linspace(alpha_th + 1e-4, alpha_bar - 1e-4, 4001)
    ps1 = np.zeros_like(alphas)
    ps2 = np.zeros_like(alphas)
    for i, a in enumerate(alphas):
        ps1[i], ps2[i] = closed_form_ps(float(a))
    i_star = int(np.argmax(ps1))
    return float(alphas[i_star]), float(ps1[i_star]), float(ps2[i_star])


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    # --- 1. Linearized plant (placeholder, no MuJoCo dependency) ---
    A_np, B_np = linearize_placeholder(q=None, qdot=None)
    A = np.asarray(A_np, dtype=np.float64)
    B = np.asarray(B_np, dtype=np.float64)

    # --- 2. LQR baselines and DARE-derived Lyapunov P_i per plant ---
    Phi_0_1, P_lyap_1 = lqr_discrete(A, B, cfg.Q1_COST, cfg.R1_COST)
    Phi_0_2, P_lyap_2 = lqr_discrete(A, B, cfg.Q2_COST, cfg.R2_COST)

    # --- 3. Representative steady-state error vector ---
    # 0.2 rad joint-tracking error and small velocity perturbation on all 7
    # DOFs. The velocity component is essential: with x = [q; 0] the
    # controller's effect (BΦ acts on velocity rows) is invisible in the
    # eq-(41) ratio, so we add a small qdot perturbation so the per-x bound
    # responds to Φ. This matches "x at the time of evaluation = a generic
    # perturbation off the target equilibrium".
    x_ss = np.concatenate([0.2 * np.ones(cfg.DU), 0.5 * np.ones(cfg.DU)])

    # --- 4. p_{s,i} at the design point alpha = alpha_1* ---
    alpha_star, ps1_star, ps2_star = find_alpha_star_ps1()
    print(f"alpha_1* = {alpha_star:.4f}  ->  ps,1 = {ps1_star:.4f},  ps,2 = {ps2_star:.4f}")

    # --- 5. Sweep Phi-strength scalar c, compute zeta* and u^Tu per plant ---
    # Range chosen to expose both the LQR optimum (c=1) and the over-aggressive
    # regime where Phi destabilises A_cl and zeta* re-grows past p_{s,i}.
    cs = np.geomspace(0.02, 5000.0, 1500)

    def sweep(Phi_0, P_lyap, rho):
        rhs_vals = np.zeros_like(cs)
        uTus     = np.zeros_like(cs)
        u0 = Phi_0 @ x_ss
        u0Tu0 = float(u0 @ u0)
        for i, c in enumerate(cs):
            Phi = c * Phi_0
            rhs_vals[i] = rhs_at_x(A, B, Phi, P_lyap, rho, x_ss)
            uTus[i] = (c ** 2) * u0Tu0
        return uTus, rhs_vals, u0Tu0

    uTu1, zeta1, u0Tu0_1 = sweep(Phi_0_1, P_lyap_1, cfg.RHO_1)
    uTu2, zeta2, u0Tu0_2 = sweep(Phi_0_2, P_lyap_2, cfg.RHO_2)

    # Inverse map: for each p_{s,i} budget, find feasible window of u^Tu
    # such that zeta_i*(c) <= p_{s,i}. zeta is U-shaped in c; sign changes
    # of (zeta - p) are interpolated in log10(u^Tu).
    def find_crossings(uTu, zeta, ps_level):
        diff = zeta - ps_level
        crossings = []
        for i in range(len(diff) - 1):
            if diff[i] == 0:
                crossings.append(float(uTu[i]))
            elif diff[i] * diff[i + 1] < 0:
                lu_a = np.log10(uTu[i])
                lu_b = np.log10(uTu[i + 1])
                t = -diff[i] / (diff[i + 1] - diff[i])
                crossings.append(float(10 ** (lu_a + t * (lu_b - lu_a))))
        return crossings

    # ps-budget grid -- physical probability range [0, 1].
    ps_grid = np.linspace(zeta1.min() * 1.001, 1.0, 400)
    uTu_max_1 = np.full_like(ps_grid, np.nan)
    uTu_min_1 = np.full_like(ps_grid, np.nan)
    for i, ps in enumerate(ps_grid):
        cs_cross = find_crossings(uTu1, zeta1, ps)
        if cs_cross:
            uTu_min_1[i] = min(cs_cross)
            uTu_max_1[i] = max(cs_cross)

    ps_grid_2 = np.linspace(zeta2.min() * 1.001, 1.0, 400)
    uTu_max_2 = np.full_like(ps_grid_2, np.nan)
    uTu_min_2 = np.full_like(ps_grid_2, np.nan)
    for i, ps in enumerate(ps_grid_2):
        cs_cross = find_crossings(uTu2, zeta2, ps)
        if cs_cross:
            uTu_min_2[i] = min(cs_cross)
            uTu_max_2[i] = max(cs_cross)

    # The operating point p_{s,i}(alpha_1*).
    cross_u1_op = find_crossings(uTu1, zeta1, ps1_star)
    cross_u2_op = find_crossings(uTu2, zeta2, ps2_star)
    feasL_u1 = min(cross_u1_op) if cross_u1_op else None
    feasR_u1 = max(cross_u1_op) if cross_u1_op else None
    feasL_u2 = min(cross_u2_op) if cross_u2_op else None
    feasR_u2 = max(cross_u2_op) if cross_u2_op else None

    # --- 6. Plot ---
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    })
    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(11.5, 4.6),
        gridspec_kw={"wspace": 0.26},
    )

    # ---- (a) Plant U1: u_1^Tu_1 budget vs p_{s,1} ----
    # Shade the feasible Phi window between the two crossings (under-control
    # branch on the left, over-aggressive on the right).
    mask1 = ~np.isnan(uTu_max_1)
    axL.fill_between(ps_grid[mask1], uTu_min_1[mask1], uTu_max_1[mask1],
                     color="tab:red", alpha=0.18,
                     label=r"feasible $\Phi$ window")
    axL.plot(ps_grid[mask1], uTu_max_1[mask1], "-", color="tab:red", lw=2.0,
             label=r"$\max\ \mathbf{u}_1^{\top}\mathbf{u}_1$  (over-aggressive bd.)")
    axL.plot(ps_grid[mask1], uTu_min_1[mask1], "--", color="tab:red", lw=1.4,
             label=r"$\min\ \mathbf{u}_1^{\top}\mathbf{u}_1$  (under-control bd.)")
    # LQR baseline horizontal reference (u_1^Tu_1 at c = 1).
    axL.axhline(u0Tu0_1, color="black", ls=":", lw=1.0,
                label=r"LQR baseline ($c=1$)")
    # Operating point p_{s,1}(alpha_1*)
    if feasR_u1 is not None:
        axL.plot(ps1_star, feasR_u1, "o", color="darkred",
                 ms=8, mfc="white", mew=1.5, zorder=6,
                 label=rf"$p_{{s,1}}(\alpha_1^*) = {ps1_star:.3f}$")
        axL.axvline(ps1_star, color="0.4", ls=":", lw=0.9)

    axL.set_xlabel(r"Success-probability budget $p_{s,1}$")
    axL.set_ylabel(r"$\mathbf{u}_1^{\top}\mathbf{u}_1 \;=\; \mathbf{x}_{\mathrm{ss}}^{\top}\Phi_1^{\top}\Phi_1\mathbf{x}_{\mathrm{ss}}$")
    axL.set_title(r"(a) Plant $U_1$ (precision, $\rho_1 = 0.90$)",
                  loc="left", fontsize=10.8)
    axL.set_yscale("log")
    axL.set_xlim(0.0, 1.0)
    axL.grid(True, which="both", alpha=0.3, ls=":")
    axL.legend(loc="lower right", framealpha=0.95, edgecolor="0.7", fontsize=8)

    # ---- (b) Plant U2 ----
    mask2 = ~np.isnan(uTu_max_2)
    axR.fill_between(ps_grid_2[mask2], uTu_min_2[mask2], uTu_max_2[mask2],
                     color="tab:blue", alpha=0.18,
                     label=r"feasible $\Phi$ window")
    axR.plot(ps_grid_2[mask2], uTu_max_2[mask2], "-", color="tab:blue", lw=2.0,
             label=r"$\max\ \mathbf{u}_2^{\top}\mathbf{u}_2$  (over-aggressive bd.)")
    axR.plot(ps_grid_2[mask2], uTu_min_2[mask2], "--", color="tab:blue", lw=1.4,
             label=r"$\min\ \mathbf{u}_2^{\top}\mathbf{u}_2$  (under-control bd.)")
    axR.axhline(u0Tu0_2, color="black", ls=":", lw=1.0,
                label=r"LQR baseline ($c=1$)")
    if feasR_u2 is not None:
        axR.plot(ps2_star, feasR_u2, "o", color="navy",
                 ms=8, mfc="white", mew=1.5, zorder=6,
                 label=rf"$p_{{s,2}}(\alpha_1^*) = {ps2_star:.3f}$")
        axR.axvline(ps2_star, color="0.4", ls=":", lw=0.9)

    axR.set_xlabel(r"Success-probability budget $p_{s,2}$")
    axR.set_ylabel(r"$\mathbf{u}_2^{\top}\mathbf{u}_2 \;=\; \mathbf{x}_{\mathrm{ss}}^{\top}\Phi_2^{\top}\Phi_2\mathbf{x}_{\mathrm{ss}}$")
    axR.set_title(r"(b) Plant $U_2$ (coarse, $\rho_2 = 0.98$)",
                  loc="left", fontsize=10.8)
    axR.set_yscale("log")
    axR.set_xlim(0.0, 1.0)
    axR.grid(True, which="both", alpha=0.3, ls=":")
    axR.legend(loc="lower right", framealpha=0.95, edgecolor="0.7", fontsize=8)

    # ---- Parameter box (right side) ----
    info = (
        rf"$\alpha_1^* = {alpha_star:.3f}$  ($\gamma_{{\mathrm{{th}}}} = {cfg.GAMMA_TH_DB}$ dB)" "\n"
        rf"$\kappa_1 = \kappa_2 = {cfg.KAPPA1}$" "\n"
        r"$\mathbf{x}_{\mathrm{ss}} = [0.2 \cdot \mathbf{1}_7;\, \mathbf{0}_7]$" "\n"
        r"$\Phi_0$: discrete LQR ($\mathcal{Q}_i, \mathcal{R}_i$ Tab. I)"
    )
    axR.text(0.02, 0.96, info, transform=axR.transAxes, ha="left", va="top",
             fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                       alpha=0.92, edgecolor="0.7"))

    fig.suptitle(
        r"Stability budget: $\Phi_i$ aggressiveness $\mathbf{u}_i^{\top}\mathbf{u}_i$"
        r" as a function of success-probability $p_{s,i}$  (eqs. 41-42)",
        fontsize=12, y=1.01,
    )
    fig.tight_layout()

    out_png = "/home/ics-5/project_cff/code/ps_vs_uTu.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")

    out_xlsx = out_png.replace(".png", ".xlsx")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
        pd.DataFrame({
            "ps1": ps_grid,
            "u1Tu1_max_feasible": uTu_max_1,
            "u1Tu1_min_feasible": uTu_min_1,
        }).to_excel(xw, sheet_name="plant_U1_inverse", index=False)
        pd.DataFrame({
            "ps2": ps_grid_2,
            "u2Tu2_max_feasible": uTu_max_2,
            "u2Tu2_min_feasible": uTu_min_2,
        }).to_excel(xw, sheet_name="plant_U2_inverse", index=False)
        pd.DataFrame({
            "c": cs,
            "u1Tu1": uTu1,
            "zeta1_star": zeta1,
            "u2Tu2": uTu2,
            "zeta2_star": zeta2,
        }).to_excel(xw, sheet_name="zeta_vs_c_raw", index=False)
        pd.DataFrame({
            "name": [
                "alpha_1_star", "ps1_at_alpha_star", "ps2_at_alpha_star",
                "rho_1", "rho_2",
                "x_ss_q_value", "u0Tu0_plant1", "u0Tu0_plant2",
                "feas_left_u1Tu1", "feas_right_u1Tu1",
                "feas_left_u2Tu2", "feas_right_u2Tu2",
                "kappa1", "kappa2", "gamma_th_dB",
            ],
            "value": [
                alpha_star, ps1_star, ps2_star,
                cfg.RHO_1, cfg.RHO_2,
                0.2, u0Tu0_1, u0Tu0_2,
                feasL_u1 if feasL_u1 is not None else float("nan"),
                feasR_u1 if feasR_u1 is not None else float("nan"),
                feasL_u2 if feasL_u2 is not None else float("nan"),
                feasR_u2 if feasR_u2 is not None else float("nan"),
                cfg.KAPPA1, cfg.KAPPA2, cfg.GAMMA_TH_DB,
            ],
        }).to_excel(xw, sheet_name="metadata", index=False)

    print(f"saved: {out_png}")
    print(f"         {out_xlsx}")
    print(f"U1: zeta1_min={zeta1.min():.3e} @ uTu={uTu1[np.argmin(zeta1)]:.3f},  "
          f"feas=({feasL_u1}, {feasR_u1})")
    print(f"U2: zeta2_min={zeta2.min():.3e} @ uTu={uTu2[np.argmin(zeta2)]:.3f},  "
          f"feas=({feasL_u2}, {feasR_u2})")


if __name__ == "__main__":
    main()
