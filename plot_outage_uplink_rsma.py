"""
plot_outage_uplink_rsma.py -- Outage probability vs alpha for the uplink-RSMA
model of Karim et al., "Uplink Rate Splitting Multiple Access With Imperfect
CSI and Interference Cancellation," IEEE WCL, vol. 14, no. 5, May 2025.

System: two uplink users U1, U2 transmit simultaneously to a single AP.
U2 splits its message into s_{2,1} and s_{2,2} with power fractions α_{2,1}
and α_{2,2} = 1 - α_{2,1}; decoding order at the AP is s_{2,1} → s_1 → s_{2,2}.

  γ_{2,1} = |ĥ_2|² ρ_2 α_{2,1} /
            ( |ĥ_2|² ρ_2 α_{2,2} + |ĥ_1|² ρ_1 + ρ_1 Ω_{h1e} + ρ_2 Ω_{h2e} + 1 )       (eq 2)
  γ_1     = |ĥ_1|² ρ_1 /
            ( (|ĥ_2|² + Ω_{h2e}) ρ_2 (α_{2,2} + α_{2,1} Ξ_2) + ρ_1 Ω_{h1e} + 1 )      (eq 3)
  γ_{2,2} = |ĥ_2|² ρ_2 α_{2,2} /
            ( |ĥ_2|² ρ_2 α_{2,1} Ξ_2 + Ω_{h2e} D_1 + (|ĥ_1|² + Ω_{h1e}) ρ_1 Ξ_1 + 1 )  (eq 4)
  with D_1 = ρ_2 (α_{2,2} + α_{2,1} Ξ_2).

P_out_1 = 1 - Pr(E_{2,1} ∩ E_1)
P_out_2 = 1 - Pr(E_{2,1} ∩ E_1 ∩ E_{2,2})

Parameter mapping cfg → paper notation:
  P1, P2                 ← cfg.P1, cfg.P2              (Tx powers)
  σ²                     ← cfg.SIGMA2_W                (noise variance)
  ρ_i = P_i / σ²
  Ω_{h_i e}              ← cfg.OMEGA1_E, cfg.OMEGA2_E  (CSIR estimation error)
  Ω̂_i                    ← cfg.OMEGA1_HAT, OMEGA2_HAT (Nakagami severity)
  Ξ_i                    ← cfg.KAPPA1, cfg.KAPPA2      (SIC imperfection)
  Nakagami m_1 = m_2 = 1 (= Rayleigh, matches the downlink baseline)

Defaults retained from paper (no analog in cfg): R_1 = 0.7, R_2 = 0.95, φ = 0.15.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as cfg


# ----- paper → cfg mapping ---------------------------------------------------
P1, P2 = float(cfg.P1), float(cfg.P2)
sigma2 = float(cfg.SIGMA2_W)
Omega_h1e = float(cfg.OMEGA1_E)
Omega_h2e = float(cfg.OMEGA2_E)
Omega1_hat = float(cfg.OMEGA1_HAT)
Omega2_hat = float(cfg.OMEGA2_HAT)
Xi1, Xi2 = float(cfg.KAPPA1), float(cfg.KAPPA2)

# Rate / threshold setup -- paper Table I defaults (cfg has no rate-split fields)
R1 = 0.7
R2 = 0.95
phi = 0.15
R_21 = phi * R2
R_22 = (1.0 - phi) * R2
gth_1 = 2.0 ** R1 - 1.0
gth_21 = 2.0 ** R_21 - 1.0
gth_22 = 2.0 ** R_22 - 1.0


def simulate(N_mc: int = 1_000_000, seed: int = 42, n_alpha: int = 200):
    rng = np.random.default_rng(seed)
    # Nakagami-m=1 ⇒ |ĥ|² ~ Exponential(scale = Ω̂)
    h1_sq = rng.exponential(scale=Omega1_hat, size=N_mc)
    h2_sq = rng.exponential(scale=Omega2_hat, size=N_mc)

    alphas = np.linspace(0.001, 0.999, n_alpha)
    P_out_1 = np.zeros_like(alphas)
    P_out_2 = np.zeros_like(alphas)
    P_21_out = np.zeros_like(alphas)
    P_11_out = np.zeros_like(alphas)
    P_22_out = np.zeros_like(alphas)

    for i, a21 in enumerate(alphas):
        a22 = 1.0 - a21

        # γ_{2,1}  (eq 2)
        g21 = (h2_sq * P2 * a21) / (
            h2_sq * P2 * a22 + h1_sq * P1
            + P1 * Omega_h1e + P2 * Omega_h2e + sigma2
        )
        # γ_1  (eq 3)
        g1 = (h1_sq * P1) / (
            (h2_sq + Omega_h2e) * P2 * (a22 + a21 * Xi2)
            + P1 * Omega_h1e + sigma2
        )
        # γ_{2,2}  (eq 4)
        D1_term = P2 * (a22 + a21 * Xi2)
        g22 = (h2_sq * P2 * a22) / (
            h2_sq * P2 * a21 * Xi2 + Omega_h2e * D1_term
            + (h1_sq + Omega_h1e) * P1 * Xi1 + sigma2
        )

        E_21 = g21 >= gth_21
        E_1 = g1 >= gth_1
        E_22 = g22 >= gth_22

        P_21_out[i] = 1.0 - E_21.mean()
        P_11_out[i] = 1.0 - E_1.mean()
        P_22_out[i] = 1.0 - E_22.mean()
        P_out_1[i] = 1.0 - (E_21 & E_1).mean()
        P_out_2[i] = 1.0 - (E_21 & E_1 & E_22).mean()

    return dict(
        alphas=alphas,
        P_out_1=P_out_1, P_out_2=P_out_2,
        P_21_out=P_21_out, P_11_out=P_11_out, P_22_out=P_22_out,
    )


def main():
    res = simulate()
    a = res["alphas"]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5.0),
                                   gridspec_kw={"wspace": 0.28})

    # ---- (a) linear-scale -----------------------------------------------------
    axL.plot(a, res["P_out_1"], "-", color="tab:red", lw=2.2,
             label=r"$P^{\mathrm{out}}_1$")
    axL.plot(a, res["P_out_2"], "-", color="tab:blue", lw=2.2,
             label=r"$P^{\mathrm{out}}_2$")
    axL.plot(a, res["P_21_out"], ":", color="0.40", lw=1.2,
             label=r"$P^{\mathrm{out}}_{2,1}$ (decode $s_{2,1}$)")
    axL.plot(a, res["P_11_out"], ":", color="tab:green", lw=1.2,
             label=r"$P^{\mathrm{out}}_{1,1}$ (decode $s_1$)")
    axL.plot(a, res["P_22_out"], ":", color="tab:purple", lw=1.2,
             label=r"$P^{\mathrm{out}}_{2,2}$ (decode $s_{2,2}$)")
    axL.set_xlabel(r"Power-split $\alpha = \alpha_{2,1}$  (with $\alpha_{2,2}=1-\alpha$)")
    axL.set_ylabel("Outage probability")
    axL.set_xlim(0, 1)
    axL.set_ylim(-0.02, 1.05)
    axL.grid(True, alpha=0.3, ls=":")
    axL.legend(loc="best", framealpha=0.95, fontsize=9)
    axL.set_title("(a) linear scale", loc="left", fontsize=10.5)

    # ---- (b) semilog --------------------------------------------------------
    eps = 1e-7
    axR.semilogy(a, np.maximum(res["P_out_1"], eps), "-", color="tab:red", lw=2.2,
                 label=r"$P^{\mathrm{out}}_1$")
    axR.semilogy(a, np.maximum(res["P_out_2"], eps), "-", color="tab:blue", lw=2.2,
                 label=r"$P^{\mathrm{out}}_2$")
    axR.semilogy(a, np.maximum(res["P_21_out"], eps), ":", color="0.40", lw=1.2,
                 label=r"$P^{\mathrm{out}}_{2,1}$")
    axR.semilogy(a, np.maximum(res["P_11_out"], eps), ":", color="tab:green", lw=1.2,
                 label=r"$P^{\mathrm{out}}_{1,1}$")
    axR.semilogy(a, np.maximum(res["P_22_out"], eps), ":", color="tab:purple", lw=1.2,
                 label=r"$P^{\mathrm{out}}_{2,2}$")
    axR.set_xlabel(r"Power-split $\alpha = \alpha_{2,1}$")
    axR.set_ylabel("Outage probability (log scale)")
    axR.set_xlim(0, 1)
    axR.set_ylim(eps, 2.0)
    axR.grid(True, which="both", alpha=0.3, ls=":")
    axR.legend(loc="best", framealpha=0.95, fontsize=9)
    axR.set_title("(b) log scale", loc="left", fontsize=10.5)

    rho1_dB = 10 * np.log10(P1 / sigma2)
    rho2_dB = 10 * np.log10(P2 / sigma2)
    fig.suptitle(
        "Uplink RSMA outage vs power-split $\\alpha$ "
        f"(Rayleigh, $\\rho_1$={rho1_dB:.1f} dB, $\\rho_2$={rho2_dB:.1f} dB, "
        f"$\\Xi_1$={Xi1}, $\\Xi_2$={Xi2}, $R_1$={R1}, $R_2$={R2}, $\\varphi$={phi})",
        fontsize=11.5, y=1.02,
    )
    fig.tight_layout()

    out_png = "/home/ics-5/project_cff/code/outage_uplink_rsma.png"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")

    # Excel export
    out_xlsx = out_png.replace(".png", ".xlsx")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
        pd.DataFrame({
            "alpha_21": res["alphas"],
            "P_out_1": res["P_out_1"],
            "P_out_2": res["P_out_2"],
            "P_21_out": res["P_21_out"],
            "P_11_out": res["P_11_out"],
            "P_22_out": res["P_22_out"],
        }).to_excel(xw, sheet_name="outage_vs_alpha", index=False)
        pd.DataFrame({
            "name": ["P1[W]", "P2[W]", "sigma2[W]", "rho1[dB]", "rho2[dB]",
                     "Omega_h1e", "Omega_h2e", "Omega1_hat", "Omega2_hat",
                     "Xi1(=kappa1)", "Xi2(=kappa2)", "R1", "R2", "phi",
                     "gth_1", "gth_21", "gth_22"],
            "value": [P1, P2, sigma2, rho1_dB, rho2_dB,
                      Omega_h1e, Omega_h2e, Omega1_hat, Omega2_hat,
                      Xi1, Xi2, R1, R2, phi,
                      gth_1, gth_21, gth_22],
        }).to_excel(xw, sheet_name="metadata", index=False)

    print(f"saved: {out_png}")
    print(f"       {out_xlsx}")
    print()
    ip1 = int(np.argmin(res["P_out_1"]))
    ip2 = int(np.argmin(res["P_out_2"]))
    print(f"P_out_1 minimum: {res['P_out_1'][ip1]:.4e} at α={res['alphas'][ip1]:.4f}")
    print(f"P_out_2 minimum: {res['P_out_2'][ip2]:.4e} at α={res['alphas'][ip2]:.4f}")
    print(f"γ_th_1={gth_1:.4f}  γ_th_{{2,1}}={gth_21:.4f}  γ_th_{{2,2}}={gth_22:.4f}")


if __name__ == "__main__":
    main()
