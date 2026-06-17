"""
plot_ps_perfect_sic.py -- Compare imperfect SIC (current config) vs. perfect
SIC (kappa1 = kappa2 = 0).

Shows:
  (a) current Table I: kappa1 = kappa2 = 0.02 -> peak p_{s,1} ~ 0.21
  (b) perfect SIC:     kappa1 = kappa2 = 0    -> feasible window extends
                                                 to alpha = 1, peak lifts
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as cfg


def sinr_coeffs(alpha, k1, k2):
    gt = cfg.GAMMA_TH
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
    # With k2 = 0, a3 = 0 (no Y-term in E3), only b3 > 0.
    a3 = gt * k2 * P2 / (P1 * D3) if D3 > 0 else np.inf
    b3 = gt * C12 / (P1 * D3) if D3 > 0 else np.inf
    return a1, b1, a2, b2, a3, b3, D1, D3


def feasible_range(k1, k2):
    gt = cfg.GAMMA_TH
    alpha_th = gt * (1.0 + gt) / ((1.0 + gt) + gt ** 2 * (1.0 - k1))
    if k1 == 0:
        alpha_max = 1.0  # no E3 upper bound from SIC residual
    else:
        alpha_max = 1.0 / (1.0 + gt * k1)
    if k1 + k2 == 0:
        alpha_c = 1.0
    else:
        alpha_c = (1.0 + k2 * gt) / (1.0 + k2 + gt * (k1 + k2))
    return alpha_th, min(alpha_max, alpha_c), alpha_max, alpha_c


def closed_form_ps(alpha, k1, k2):
    lam1, lam2 = cfg.LAMBDA1, cfg.LAMBDA2
    a1, b1, a2, b2, a3, b3, D1, D3 = sinr_coeffs(alpha, k1, k2)
    if 1.0 - a1 * a2 <= 0.0:
        return 0.0, 0.0
    if D3 <= 0.0:
        # E3 infeasible
        return 0.0, _ps2_only(alpha, k1, k2)

    mu1 = a1 * lam1 + lam2
    mu2 = lam1 / a2 + lam2
    mu3 = a3 * lam1 + lam2

    y0 = (a2 * b1 + b2) / (1.0 - a1 * a2)
    ps2 = (lam2 / mu1) * np.exp(-lam1 * b1 - mu1 * y0) \
        - (lam2 / mu2) * np.exp(lam1 * b2 / a2 - mu2 * y0)

    if k2 == 0 and a3 == 0:
        # a3 = 0: E3 is just X >= b3 (constant lower bound, no slope).
        # ps1 = Pr(E1, E2, X >= b3). Handle directly by MC-style integration
        # fallback: use the generic formula which still holds as long as
        # a1 > a3 = 0 and y_c = b3/a1 (finite).
        y_c = (b3 - b1) / (a1 - a3)
    else:
        y_c = (b3 - b1) / (a1 - a3 + 1e-30)

    y0_B = (a2 * b3 + b2) / (1.0 - a3 * a2) if (1.0 - a3 * a2) > 0 else np.inf
    ytilde0 = max(y0, y0_B)

    if a1 <= a3:
        a1, b1, mu1, a3, b3, mu3 = a3, b3, mu3, a1, b1, mu1
        y_c = (b3 - b1) / (a1 - a3 + 1e-30)

    ps1 = (
        (lam2 / mu3) * (np.exp(-lam1 * b3 - mu3 * ytilde0)
                        - np.exp(-lam1 * b3 - mu3 * y_c))
        + (lam2 / mu1) * np.exp(-lam1 * b1 - mu1 * y_c)
        - (lam2 / mu2) * np.exp(lam1 * b2 / a2 - mu2 * ytilde0)
    )
    return float(np.clip(ps1, 0.0, 1.0)), float(np.clip(ps2, 0.0, 1.0))


def _ps2_only(alpha, k1, k2):
    lam1, lam2 = cfg.LAMBDA1, cfg.LAMBDA2
    a1, b1, a2, b2, *_ = sinr_coeffs(alpha, k1, k2)
    if 1.0 - a1 * a2 <= 0.0:
        return 0.0
    mu1 = a1 * lam1 + lam2
    mu2 = lam1 / a2 + lam2
    y0 = (a2 * b1 + b2) / (1.0 - a1 * a2)
    v = (lam2 / mu1) * np.exp(-lam1 * b1 - mu1 * y0) \
        - (lam2 / mu2) * np.exp(lam1 * b2 / a2 - mu2 * y0)
    return float(np.clip(v, 0.0, 1.0))


def monte_carlo_ps(alpha, k1, k2, X, Y):
    gt = cfg.GAMMA_TH
    P1, P2 = cfg.P1, cfg.P2
    O1e, O2e = cfg.OMEGA1_E, cfg.OMEGA2_E
    s2 = cfg.SIGMA2_W
    eta1 = 1.0 - (1.0 - k1) * alpha
    g11 = (alpha * P1 * X) / ((1 - alpha) * P1 * X + P2 * Y + P1 * O1e + P2 * O2e + s2)
    g2 = (P2 * Y) / (eta1 * P1 * (X + O1e) + P2 * O2e + s2)
    den3 = k1 * alpha * P1 * X + k2 * P2 * (Y + O2e) + eta1 * P1 * O1e + s2
    g12 = np.where(den3 > 0, ((1 - alpha) * P1 * X) / np.maximum(den3, 1e-30), 0.0)
    E1 = g11 >= gt
    E2 = g2 >= gt
    E3 = g12 >= gt
    return float(np.mean(E1 & E2 & E3)), float(np.mean(E1 & E2))


def run_scenario(k1, k2, N=2_000_000, seed=42):
    ath, abar, amax, ac = feasible_range(k1, k2)
    rng = np.random.default_rng(seed)
    X = rng.exponential(scale=cfg.OMEGA1_HAT, size=N)
    Y = rng.exponential(scale=cfg.OMEGA2_HAT, size=N)

    alphas_mc = np.unique(np.concatenate([
        np.linspace(0.005, 0.9999, 180),
        np.linspace(max(0.0, ath - 0.01), min(1.0, amax + 0.01), 120),
    ]))
    ps1_mc = np.zeros_like(alphas_mc)
    ps2_mc = np.zeros_like(alphas_mc)
    for i, a in enumerate(alphas_mc):
        ps1_mc[i], ps2_mc[i] = monte_carlo_ps(float(a), k1, k2, X, Y)

    eps = 1e-4
    cf_hi = min(abar, 1.0 - 1e-3)
    alphas_cf = np.linspace(ath + eps, cf_hi - eps, 400)
    ps1_cf = np.zeros_like(alphas_cf)
    ps2_cf = np.zeros_like(alphas_cf)
    for i, a in enumerate(alphas_cf):
        ps1_cf[i], ps2_cf[i] = closed_form_ps(float(a), k1, k2)

    return dict(
        ath=ath, abar=abar, amax=amax, ac=ac, k1=k1, k2=k2,
        alphas_mc=alphas_mc, ps1_mc=ps1_mc, ps2_mc=ps2_mc,
        alphas_cf=alphas_cf, ps1_cf=ps1_cf, ps2_cf=ps2_cf,
    )


def plot_panel(ax, res, title):
    ath, abar, amax = res["ath"], res["abar"], res["amax"]
    ac = res["ac"]

    # Shaded feasible window
    ax.axvspan(ath, abar, color="0.88", alpha=0.6, zorder=0,
               label=r"feasible window $(\alpha_{\mathrm{th}}, \bar\alpha)$")

    # MC
    ax.plot(res["alphas_mc"], res["ps2_mc"], "-", color="tab:blue", lw=1.5,
            alpha=0.85, label=r"$p_{s,2}$ Monte Carlo")
    ax.plot(res["alphas_mc"], res["ps1_mc"], "-", color="tab:red", lw=1.5,
            alpha=0.9, label=r"$p_{s,1}$ Monte Carlo")
    # Closed form
    ax.plot(res["alphas_cf"], res["ps2_cf"], "--", color="navy", lw=2.0,
            label=r"$p_{s,2}$ closed form (Thm. 1)")
    ax.plot(res["alphas_cf"], res["ps1_cf"], "--", color="darkred", lw=2.0,
            label=r"$p_{s,1}$ closed form (Thm. 1)")

    # Boundary lines
    ax.axvline(ath, color="0.35", ls="--", lw=0.9)
    if amax < 1.0 - 1e-3:
        ax.axvline(amax, color="firebrick", ls=":", lw=1.1)

    # Peak annotation (from MC)
    ip = int(np.argmax(res["ps1_mc"]))
    a_p, p_p = res["alphas_mc"][ip], res["ps1_mc"][ip]
    ax.plot(a_p, p_p, marker="*", color="darkred", ms=12,
            mec="black", mew=0.6, zorder=6)
    ax.annotate(
        rf"$\alpha^*_1 = {a_p:.3f}$" "\n"
        rf"$p_{{s,1}}(\alpha^*_1) = {p_p:.3f}$",
        xy=(a_p, p_p),
        xytext=(a_p - 0.30, p_p + 0.08),
        arrowprops=dict(arrowstyle="->", color="darkred", lw=0.9),
        color="darkred", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  alpha=0.9, edgecolor="darkred", lw=0.7),
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel(r"Power-splitting ratio $\alpha$")
    ax.set_ylabel(r"Success probability")
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.grid(True, alpha=0.3, ls=":")
    ax.legend(loc="upper left", framealpha=0.95, edgecolor="0.7",
              fontsize=8.5)


def main():
    res_imp = run_scenario(k1=cfg.KAPPA1, k2=cfg.KAPPA2)
    res_perf = run_scenario(k1=0.0, k2=0.0)

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
    })
    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(12.0, 4.7),
        gridspec_kw={"wspace": 0.22},
    )
    plot_panel(
        axL, res_imp,
        rf"(a) imperfect SIC: $\kappa_1=\kappa_2={cfg.KAPPA1}$  "
        rf"$\Rightarrow$  $\bar\alpha={res_imp['abar']:.3f}$"
    )
    plot_panel(
        axR, res_perf,
        r"(b) perfect SIC: $\kappa_1=\kappa_2=0$  "
        rf"$\Rightarrow$  $\bar\alpha=1$"
    )

    fig.suptitle(
        r"Effect of SIC imperfection on joint success probabilities "
        rf"($\gamma_{{\mathrm{{th}}}}={cfg.GAMMA_TH_DB}$ dB, "
        rf"$d_1={cfg.D1_M:.0f}$ m, $d_2={cfg.D2_M:.0f}$ m, Rayleigh fading)",
        fontsize=12, y=1.00,
    )
    fig.tight_layout()
    out_png = "/home/ics-5/project_cff/code/ps_vs_alpha_sic.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")

    # Excel export: one sheet per SIC scenario + metadata
    out_xlsx = out_png.replace(".png", ".xlsx")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
        for label, r in [("imperfect_SIC", res_imp), ("perfect_SIC", res_perf)]:
            pd.DataFrame({
                "alpha": r["alphas_mc"],
                "ps1_MC": r["ps1_mc"],
                "ps2_MC": r["ps2_mc"],
            }).to_excel(xw, sheet_name=f"{label}_MC", index=False)
            pd.DataFrame({
                "alpha": r["alphas_cf"],
                "ps1_closed_form": r["ps1_cf"],
                "ps2_closed_form": r["ps2_cf"],
            }).to_excel(xw, sheet_name=f"{label}_CF", index=False)

        def _peak(r):
            i = int(np.argmax(r["ps1_mc"]))
            return r["alphas_mc"][i], r["ps1_mc"][i]
        a_imp, p_imp = _peak(res_imp)
        a_perf, p_perf = _peak(res_perf)
        pd.DataFrame({
            "name": [
                "gamma_th_dB", "d1_m", "d2_m",
                "imp_kappa1", "imp_kappa2",
                "imp_alpha_th", "imp_alpha_c", "imp_alpha_max", "imp_alpha_bar",
                "imp_alpha_peak", "imp_ps1_peak",
                "perf_kappa1", "perf_kappa2",
                "perf_alpha_th", "perf_alpha_c", "perf_alpha_max", "perf_alpha_bar",
                "perf_alpha_peak", "perf_ps1_peak",
            ],
            "value": [
                cfg.GAMMA_TH_DB, cfg.D1_M, cfg.D2_M,
                res_imp["k1"], res_imp["k2"],
                res_imp["ath"], res_imp["ac"], res_imp["amax"], res_imp["abar"],
                a_imp, p_imp,
                res_perf["k1"], res_perf["k2"],
                res_perf["ath"], res_perf["ac"], res_perf["amax"], res_perf["abar"],
                a_perf, p_perf,
            ],
        }).to_excel(xw, sheet_name="metadata", index=False)

    print(f"saved: {out_png}")
    print(f"         {out_xlsx}")

    print("\n--- imperfect SIC (current Table I) ---")
    print(f"  alpha_th={res_imp['ath']:.4f}, alpha_c={res_imp['ac']:.4f}, "
          f"alpha_max={res_imp['amax']:.4f}, alpha_bar={res_imp['abar']:.4f}")
    ip = int(np.argmax(res_imp["ps1_mc"]))
    print(f"  ps1 peak = {res_imp['ps1_mc'][ip]:.4f} at alpha={res_imp['alphas_mc'][ip]:.4f}")
    print(f"  ps2 max at alpha=0.99 = {res_imp['ps2_mc'][np.argmin(np.abs(res_imp['alphas_mc']-0.99))]:.4f}")

    print("\n--- perfect SIC (kappa = 0) ---")
    print(f"  alpha_th={res_perf['ath']:.4f}, alpha_c={res_perf['ac']:.4f}, "
          f"alpha_max={res_perf['amax']:.4f}, alpha_bar={res_perf['abar']:.4f}")
    ip = int(np.argmax(res_perf["ps1_mc"]))
    print(f"  ps1 peak = {res_perf['ps1_mc'][ip]:.4f} at alpha={res_perf['alphas_mc'][ip]:.4f}")
    print(f"  ps2 max at alpha=0.99 = {res_perf['ps2_mc'][np.argmin(np.abs(res_perf['alphas_mc']-0.99))]:.4f}")


if __name__ == "__main__":
    main()
