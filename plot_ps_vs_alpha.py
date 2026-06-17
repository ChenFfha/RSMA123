"""
plot_ps_vs_alpha.py -- Journal-quality plot of p_{s,1}(alpha) and
p_{s,2}(alpha) versus alpha.

Zooms to [alpha_th - margin, alpha_max + margin]: everything below
alpha_th is mathematically p_s ~ 0 (y_0 -> infinity), so a full [0,1]
x-axis wastes canvas. Beyond alpha_max, E_3 is infeasible and p_{s,1}
collapses to 0 (right endpoint of Proposition 1 Part 3).

Overlays closed-form (Theorem 1, eqs. 34-35) inside (alpha_th, alpha_bar)
and Monte Carlo (ground truth) across the whole zoomed window.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as cfg


def sinr_coeffs(alpha):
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

    a1 = gt * P2 / (P1 * D1)
    b1 = gt * C11 / (P1 * D1)
    a2 = gt * eta1 * P1 / P2
    b2 = gt * C2 / P2
    a3 = gt * k2 * P2 / (P1 * D3)
    b3 = gt * C12 / (P1 * D3)
    return a1, b1, a2, b2, a3, b3


def feasible_range():
    gt, k1, k2 = cfg.GAMMA_TH, cfg.KAPPA1, cfg.KAPPA2
    alpha_th = gt * (1.0 + gt) / ((1.0 + gt) + gt ** 2 * (1.0 - k1))
    alpha_max = 1.0 / (1.0 + gt * k1)
    alpha_c = (1.0 + k2 * gt) / (1.0 + k2 + gt * (k1 + k2))
    return alpha_th, min(alpha_max, alpha_c), alpha_max, alpha_c


def closed_form_ps(alpha):
    """Eqs. (34)-(35) under Rayleigh fading."""
    lam1, lam2 = cfg.LAMBDA1, cfg.LAMBDA2
    a1, b1, a2, b2, a3, b3 = sinr_coeffs(alpha)
    if 1.0 - a1 * a2 <= 0.0:
        return 0.0, 0.0

    mu1 = a1 * lam1 + lam2
    mu2 = lam1 / a2 + lam2
    mu3 = a3 * lam1 + lam2

    y0 = (a2 * b1 + b2) / (1.0 - a1 * a2)
    ps2 = (lam2 / mu1) * np.exp(-lam1 * b1 - mu1 * y0) \
        - (lam2 / mu2) * np.exp(lam1 * b2 / a2 - mu2 * y0)

    y0_B = (a2 * b3 + b2) / (1.0 - a3 * a2) if (1.0 - a3 * a2) > 0 else np.inf
    ytilde0 = max(y0, y0_B)
    if a1 <= a3:
        a1, b1, mu1, a3, b3, mu3 = a3, b3, mu3, a1, b1, mu1
    y_c = (b3 - b1) / (a1 - a3)

    ps1 = (
        (lam2 / mu3) * (np.exp(-lam1 * b3 - mu3 * ytilde0)
                        - np.exp(-lam1 * b3 - mu3 * y_c))
        + (lam2 / mu1) * np.exp(-lam1 * b1 - mu1 * y_c)
        - (lam2 / mu2) * np.exp(lam1 * b2 / a2 - mu2 * ytilde0)
    )
    return float(np.clip(ps1, 0.0, 1.0)), float(np.clip(ps2, 0.0, 1.0))


def monte_carlo_ps(alpha, X, Y):
    gt = cfg.GAMMA_TH
    k1, k2 = cfg.KAPPA1, cfg.KAPPA2
    P1, P2 = cfg.P1, cfg.P2
    O1e, O2e = cfg.OMEGA1_E, cfg.OMEGA2_E
    s2 = cfg.SIGMA2_W
    eta1 = 1.0 - (1.0 - k1) * alpha
    g11 = (alpha * P1 * X) / ((1 - alpha) * P1 * X + P2 * Y + P1 * O1e + P2 * O2e + s2)
    g2 = (P2 * Y) / (eta1 * P1 * (X + O1e) + P2 * O2e + s2)
    g12 = ((1 - alpha) * P1 * X) / (
        k1 * alpha * P1 * X + k2 * P2 * (Y + O2e) + eta1 * P1 * O1e + s2
    )
    E1 = g11 >= gt
    E2 = g2 >= gt
    E3 = g12 >= gt
    return float(np.mean(E1 & E2 & E3)), float(np.mean(E1 & E2))


def main():
    alpha_th, alpha_bar, alpha_max, alpha_c = feasible_range()

    # Zoom window for the detail panel
    margin_lo = 0.01
    margin_hi = 0.015
    x_zoom_lo = max(0.0, alpha_th - margin_lo)
    x_zoom_hi = min(1.0, alpha_max + margin_hi)

    # Closed-form on a dense grid inside (alpha_th, alpha_bar)
    alphas_cf = np.linspace(alpha_th + 1e-4, alpha_bar - 1e-4, 400)
    ps1_cf = np.zeros_like(alphas_cf)
    ps2_cf = np.zeros_like(alphas_cf)
    for i, a in enumerate(alphas_cf):
        ps1_cf[i], ps2_cf[i] = closed_form_ps(float(a))

    # Monte Carlo with a shared sample pool
    rng = np.random.default_rng(42)
    N = 2_000_000
    X = rng.exponential(scale=cfg.OMEGA1_HAT, size=N)
    Y = rng.exponential(scale=cfg.OMEGA2_HAT, size=N)

    # (a) Overview [0,1]: dense MC across full range, incl. refined sampling
    #     near the drop-off so the peak/decay is resolved at full-range scale.
    alphas_full = np.unique(np.concatenate([
        np.linspace(0.005, 0.995, 120),
        np.linspace(alpha_th - 0.01, alpha_max + 0.01, 120),
    ]))
    ps1_full = np.zeros_like(alphas_full)
    ps2_full = np.zeros_like(alphas_full)
    for i, a in enumerate(alphas_full):
        ps1_full[i], ps2_full[i] = monte_carlo_ps(float(a), X, Y)

    # Closed-form sampled over [0,1] — evaluated only inside (alpha_th, alpha_bar),
    # zero elsewhere (by construction of Theorem 1's feasible window).
    ps1_cf_full = np.zeros_like(alphas_full)
    ps2_cf_full = np.zeros_like(alphas_full)
    in_window = (alphas_full > alpha_th) & (alphas_full < alpha_bar)
    for i, a in enumerate(alphas_full):
        if in_window[i]:
            ps1_cf_full[i], ps2_cf_full[i] = closed_form_ps(float(a))

    # (b) Zoom panel: fine MC near peak
    alphas_mc = np.linspace(x_zoom_lo, x_zoom_hi, 90)
    ps1_mc = np.zeros_like(alphas_mc)
    ps2_mc = np.zeros_like(alphas_mc)
    for i, a in enumerate(alphas_mc):
        ps1_mc[i], ps2_mc[i] = monte_carlo_ps(float(a), X, Y)

    # Validation markers at a few closed-form-valid points
    alphas_mk = np.linspace(alpha_th + 0.005, alpha_bar - 0.002, 7)
    ps1_mk = np.zeros_like(alphas_mk)
    ps2_mk = np.zeros_like(alphas_mk)
    for i, a in enumerate(alphas_mk):
        ps1_mk[i], ps2_mk[i] = monte_carlo_ps(float(a), X, Y)

    # Peak from MC
    i_peak = int(np.argmax(ps1_mc))
    alpha_peak = alphas_mc[i_peak]
    ps1_peak = ps1_mc[i_peak]

    # ---- Plot: two panels (overview [0,1] + zoom) ----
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
        gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.22},
    )

    # ======== (a) Overview alpha in [0, 1] ========
    axL.axvspan(alpha_th, alpha_bar, color="0.88", alpha=0.6, zorder=0,
                label=r"feasible window $(\alpha_{\mathrm{th}}, \bar\alpha)$")
    # MC (full range)
    axL.plot(alphas_full, ps2_full, "-", color="tab:blue", lw=1.4, alpha=0.8,
             label=r"$p_{s,2}$ Monte Carlo")
    axL.plot(alphas_full, ps1_full, "-", color="tab:red", lw=1.4, alpha=0.9,
             label=r"$p_{s,1}$ Monte Carlo")
    # Closed form (feasible window only)
    axL.plot(alphas_full[in_window], ps2_cf_full[in_window], "--",
             color="navy", lw=2.0, label=r"$p_{s,2}$ closed form, Thm. 1")
    axL.plot(alphas_full[in_window], ps1_cf_full[in_window], "--",
             color="darkred", lw=2.0, label=r"$p_{s,1}$ closed form, Thm. 1")

    axL.axvline(alpha_th, color="0.35", ls="--", lw=0.9)
    axL.axvline(alpha_max, color="firebrick", ls=":", lw=1.1)

    yL_max = max(ps2_full.max(), 0.45) * 1.08
    axL.set_xlim(0.0, 1.0)
    axL.set_ylim(0.0, yL_max)
    axL.set_xlabel(r"Power-splitting ratio $\alpha$")
    axL.set_ylabel(r"Success probability")
    axL.set_title(r"(a) Overview: $\alpha \in [0, 1]$ — full-domain agreement",
                  loc="left", fontsize=10.5)
    axL.grid(True, alpha=0.3, ls=":")

    # Boundary labels (top of panel)
    axL.text(alpha_th - 0.005, yL_max * 0.93, r"$\alpha_{\mathrm{th}}$",
             ha="right", va="top", color="0.25", fontsize=10)
    axL.text(alpha_max + 0.005, yL_max * 0.93, r"$\alpha_{\max}$",
             ha="left", va="top", color="firebrick", fontsize=10)

    # "see panel (b)" pointer
    axL.annotate(
        "see panel (b)",
        xy=((x_zoom_lo + x_zoom_hi) / 2, yL_max * 0.18),
        xytext=(0.55, 0.55), textcoords="axes fraction",
        ha="left", va="center", fontsize=9, color="0.25",
        arrowprops=dict(arrowstyle="->", color="0.35", lw=0.9,
                        connectionstyle="arc3,rad=-0.2"),
    )

    handles, labels = axL.get_legend_handles_labels()
    order = [3, 4, 1, 2, 0]
    axL.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="upper left", framealpha=0.95, edgecolor="0.7")

    mantissa, exp = f"{N:.0e}".split("e")
    n_mc_tex = rf"{int(mantissa)}\times 10^{{{int(exp)}}}"
    axL.text(
        0.98, 0.04,
        rf"$\gamma_{{\mathrm{{th}}}}={cfg.GAMMA_TH_DB}$ dB" "\n"
        rf"$\kappa_1={cfg.KAPPA1}$,  $\kappa_2={cfg.KAPPA2}$" "\n"
        rf"$d_1={cfg.D1_M:.0f}$ m,  $d_2={cfg.D2_M:.0f}$ m" "\n"
        rf"$N_{{\mathrm{{MC}}}}={n_mc_tex}$",
        transform=axL.transAxes, ha="right", va="bottom", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                  alpha=0.9, edgecolor="0.7"),
    )

    # ======== (b) Zoom panel ========
    axR.axvspan(alpha_th, alpha_bar, color="0.88", alpha=0.6, zorder=0)
    axR.plot(alphas_mc, ps2_mc, "-", color="tab:blue", lw=1.6, alpha=0.8)
    axR.plot(alphas_mc, ps1_mc, "-", color="tab:red", lw=1.6, alpha=0.9)
    axR.plot(alphas_cf, ps2_cf, "--", color="navy", lw=2.2)
    axR.plot(alphas_cf, ps1_cf, "--", color="darkred", lw=2.2)
    axR.plot(alphas_mk, ps2_mk, "o", color="navy", ms=5.5, mfc="white",
             mew=1.3, zorder=5)
    axR.plot(alphas_mk, ps1_mk, "s", color="darkred", ms=5.5, mfc="white",
             mew=1.3, zorder=5)

    axR.axvline(alpha_th, color="0.35", ls="--", lw=0.9)
    axR.axvline(alpha_c, color="0.35", ls="--", lw=0.9)
    axR.axvline(alpha_max, color="firebrick", ls=":", lw=1.2)
    axR.plot(alpha_peak, ps1_peak, marker="*", color="darkred", ms=13,
             mec="black", mew=0.7, zorder=6)

    yR_max = ps1_mc.max() * 1.9
    axR.set_xlim(x_zoom_lo, x_zoom_hi)
    axR.set_ylim(0.0, yR_max)
    axR.set_xlabel(r"Power-splitting ratio $\alpha$")
    axR.set_ylabel(r"Success probability")
    axR.set_title(r"(b) Zoom: feasible window + $\mathcal{E}_3$ collapse band",
                  loc="left", fontsize=10.5)
    axR.grid(True, alpha=0.3, ls=":")

    y_lbl = yR_max * 0.58
    axR.text(alpha_th - 0.0015, y_lbl, r"$\alpha_{\mathrm{th}}$",
             ha="right", va="center", color="0.25", fontsize=10.5)
    axR.text(alpha_c + 0.0015, y_lbl, r"$\alpha_c{=}\bar\alpha$",
             ha="left", va="center", color="0.25", fontsize=10.5)
    axR.text(alpha_max + 0.0015, y_lbl, r"$\alpha_{\max}$",
             ha="left", va="center", color="firebrick", fontsize=10.5)

    axR.annotate(
        rf"interior peak" "\n"
        rf"$\alpha^*_1 = {alpha_peak:.3f}$" "\n"
        rf"$p_{{s,1}}(\alpha^*_1) = {ps1_peak:.3f}$",
        xy=(alpha_peak, ps1_peak),
        xytext=(alpha_peak - 0.035, ps1_peak + yR_max * 0.22),
        arrowprops=dict(arrowstyle="->", color="darkred", lw=1.0),
        color="darkred", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  alpha=0.9, edgecolor="darkred", lw=0.7),
    )

    fig.suptitle(
        r"Joint success probabilities under Rayleigh fading — closed form (Thm. 1) vs. Monte Carlo",
        fontsize=12, y=1.00,
    )
    fig.tight_layout()

    out_png = "/home/ics-5/project_cff/code/ps_vs_alpha.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")

    # Excel export: one sheet per panel + metadata sheet
    out_xlsx = out_png.replace(".png", ".xlsx")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
        pd.DataFrame({
            "alpha": alphas_full,
            "ps1_MC": ps1_full,
            "ps2_MC": ps2_full,
            "ps1_closed_form": ps1_cf_full,
            "ps2_closed_form": ps2_cf_full,
            "in_feasible_window": in_window.astype(int),
        }).to_excel(xw, sheet_name="panel_a_overview", index=False)
        pd.DataFrame({
            "alpha": alphas_mc,
            "ps1_MC": ps1_mc,
            "ps2_MC": ps2_mc,
        }).to_excel(xw, sheet_name="panel_b_zoom_MC", index=False)
        pd.DataFrame({
            "alpha": alphas_cf,
            "ps1_closed_form": ps1_cf,
            "ps2_closed_form": ps2_cf,
        }).to_excel(xw, sheet_name="panel_b_zoom_CF", index=False)
        pd.DataFrame({
            "alpha_validation": alphas_mk,
            "ps1_MC": ps1_mk,
            "ps2_MC": ps2_mk,
        }).to_excel(xw, sheet_name="validation_markers", index=False)
        pd.DataFrame({
            "name": [
                "gamma_th_dB", "kappa1", "kappa2", "d1_m", "d2_m",
                "P_max_dBm", "sigma2_dBm", "N_p",
                "Omega1_hat", "Omega2_hat", "lambda1", "lambda2",
                "alpha_th", "alpha_c", "alpha_max", "alpha_bar",
                "alpha_peak_ps1", "ps1_peak", "N_MC",
            ],
            "value": [
                cfg.GAMMA_TH_DB, cfg.KAPPA1, cfg.KAPPA2, cfg.D1_M, cfg.D2_M,
                cfg.P_MAX_DBM, cfg.SIGMA2_DBM, cfg.N_P,
                cfg.OMEGA1_HAT, cfg.OMEGA2_HAT, cfg.LAMBDA1, cfg.LAMBDA2,
                alpha_th, alpha_c, alpha_max, alpha_bar,
                alpha_peak, ps1_peak, N,
            ],
        }).to_excel(xw, sheet_name="metadata", index=False)

    print(f"saved: {out_png}")
    print(f"         {out_xlsx}")
    print(f"alpha_th={alpha_th:.4f}, alpha_c={alpha_c:.4f}, "
          f"alpha_max={alpha_max:.4f}, alpha_bar={alpha_bar:.4f}")
    print(f"alpha*_1={alpha_peak:.4f}, ps1_peak={ps1_peak:.4f}")


if __name__ == "__main__":
    main()
