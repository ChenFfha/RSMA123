"""
plot_psucc_uplink_rsma.py -- Success probability (1 − P_out) vs α for the
uplink-RSMA model of Karim et al. (IEEE WCL 14(5), May 2025), using the
paper's closed-form outage expressions (eqs 5, 6, 7, 8, 10) under OUR
experimental setup (single GAMMA_TH = 0 dB shared across all three
streams; no rate-allocation factor φ since our setup uses a single
SINR threshold per decoding step).

Parameter mapping cfg → paper:
  ρ_i = P_i / σ²              ← cfg.P1, cfg.P2, cfg.SIGMA2_W
  Ω̂_i                          ← cfg.OMEGA1_HAT, cfg.OMEGA2_HAT
  Ω_{h_i e}                    ← cfg.OMEGA1_E, cfg.OMEGA2_E
  Ξ_1, Ξ_2 (SIC imperfection) ← cfg.KAPPA1, cfg.KAPPA2
  m_1, m_2                    ← cfg.M_SHAPE_1, cfg.M_SHAPE_2  (= 1: Rayleigh)
  γ_th_1 = γ_th_{2,1} = γ_th_{2,2}  ← cfg.GAMMA_TH  (= 1.0 ⇔ 0 dB)
  α_{2,1} = α  (sweep);   α_{2,2} = 1 − α

Plots 1 − P_out_1 and 1 − P_out_2 (paper's interpretation: probability the
respective user is NOT in outage = decode succeeds). Validates the
closed-form against Monte Carlo.
"""

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import comb, lgamma, factorial

import torch
import config as cfg
from analytical import feasible_alpha_range, success_probabilities as our_success_probs


# ---- paper ↔ cfg ------------------------------------------------------------
P1, P2     = float(cfg.P1), float(cfg.P2)
sigma2     = float(cfg.SIGMA2_W)
rho1       = P1 / sigma2
rho2       = P2 / sigma2
Omega1_hat = float(cfg.OMEGA1_HAT)
Omega2_hat = float(cfg.OMEGA2_HAT)
Omega_h1e  = float(cfg.OMEGA1_E)
Omega_h2e  = float(cfg.OMEGA2_E)
Xi1        = float(cfg.KAPPA1)
Xi2        = float(cfg.KAPPA2)
m1         = int(cfg.M_SHAPE_1)
m2         = int(cfg.M_SHAPE_2)

# Single GAMMA_TH for all three streams (our setup convention).
GAMMA_TH = float(cfg.GAMMA_TH)
gth_1   = GAMMA_TH
gth_21  = GAMMA_TH
gth_22  = GAMMA_TH


# ============================================================================
# Closed-form outage (paper eqs 6, 7, 8) — general Nakagami-m; for m_i = 1
# the double sums collapse to a single term and reduce to closed Rayleigh form.
# ============================================================================
def _double_sum_outage(m_outer, m_inner, T, A_pq_a, A_pq_b, C):
    """Evaluate Karim's outage CDF integral in closed form.

    Generic form shared by Pout_{2,1} (eq 6) and Pout_{2,2} (eq 8):
        Pout = 1 − Σ_{p=0..m_outer-1} Σ_{q=0..p} (p choose q)
               · (T·A_pq_a)^q · (T·A_pq_b)^{p−q} · exp(-T·A_pq_b)
               · C^{m_inner} · Γ(m_inner+q)
               / [Γ(m_inner) · p! · (C + T·A_pq_a)^{m_inner+q}]

    Subscript convention matches the paper:
      A_pq_a multiplies the |ĥ|² term that gets averaged over (=> sum index q),
      A_pq_b multiplies the deterministic CSI-error / noise term.
      C = m_inner / Ω̂_inner   (the Gamma-CDF parameter for that user).
    """
    if T <= 0.0 or not math.isfinite(T):
        # Negative T means the threshold is unachievable for any |ĥ|² > 0
        # ⇒ outage is certain.
        return 1.0
    s = 0.0
    for p in range(m_outer):
        outer_p_fact = factorial(p)
        for q in range(p + 1):
            log_binom = lgamma(p + 1) - lgamma(q + 1) - lgamma(p - q + 1)
            # avoid 0^0: when (p−q)=0 the factor (T·A_pq_b)^0 ≡ 1 even if A_pq_b=0
            term_a = (T * A_pq_a) ** q if q > 0 else 1.0
            term_b = (T * A_pq_b) ** (p - q) if (p - q) > 0 else 1.0
            log_num = (math.log(C) * m_inner
                       + lgamma(m_inner + q))
            log_den = (lgamma(m_inner)
                       + math.log(outer_p_fact)
                       + math.log(C + T * A_pq_a) * (m_inner + q))
            s += (math.exp(log_binom + log_num - log_den + math.log(term_a) + math.log(term_b)
                           if term_a > 0 and term_b > 0
                           else log_binom + log_num - log_den) * math.exp(-T * A_pq_b)
                  if (term_a > 0 and term_b > 0)
                  else 0.0)
    return 1.0 - s


def _closed_form_simple(T, A_a, A_b, C, m_inner, m_outer):
    """Cleaner numerical implementation of the same sum without log tricks.
    More numerically stable when terms are small."""
    if T <= 0.0 or not math.isfinite(T):
        return 1.0
    s = 0.0
    for p in range(m_outer):
        for q in range(p + 1):
            binom = comb(p, q)
            ta = (T * A_a) ** q
            tb = (T * A_b) ** (p - q)
            num = binom * ta * tb * math.exp(-T * A_b) \
                  * (C ** m_inner) * math.gamma(m_inner + q)
            den = math.gamma(m_inner) * math.factorial(p) \
                  * (C + T * A_a) ** (m_inner + q)
            s += num / den
    return 1.0 - s


def pout_21_closed(alpha):
    """eq 6: outage on s_{2,1}. CDF averaged is over |ĥ_2|², with |ĥ_1|²
    appearing inside (averaged via the Gamma MGF).
    """
    a21 = alpha
    a22 = 1.0 - alpha
    if a21 - gth_21 * a22 <= 0.0:
        return 1.0          # threshold unachievable
    T = m2 * gth_21 / (Omega2_hat * rho2 * (a21 - gth_21 * a22))
    A_b = rho1 * Omega_h1e + rho2 * Omega_h2e + 1.0
    A_a = rho1
    C = m1 / Omega1_hat
    return _closed_form_simple(T, A_a, A_b, C, m_inner=m1, m_outer=m2)


def pout_11_closed(alpha):
    """eq 7: outage on s_1 given s_{2,1} succeeded."""
    a21 = alpha
    a22 = 1.0 - alpha
    G = m1 * gth_1 / (Omega1_hat * rho1)
    A_b = rho1 * Omega_h1e + rho2 * Omega_h2e * (a22 + a21 * Xi2) + 1.0
    A_a = rho2 * (a22 + a21 * Xi2)
    C = m2 / Omega2_hat
    return _closed_form_simple(G, A_a, A_b, C, m_inner=m2, m_outer=m1)


def pout_22_closed(alpha):
    """eq 8: outage on s_{2,2} after s_{2,1} and s_1 succeeded."""
    a21 = alpha
    a22 = 1.0 - alpha
    if a22 - gth_22 * a21 * Xi2 <= 0.0:
        return 1.0
    T = m2 * gth_22 / (Omega2_hat * rho2 * (a22 - gth_22 * a21 * Xi2))
    A_b = rho1 * Omega_h1e * Xi1 + rho2 * Omega_h2e * (a22 + a21 * Xi2) + 1.0
    A_a = rho1 * Xi1
    C = m1 / Omega1_hat
    return _closed_form_simple(T, A_a, A_b, C, m_inner=m1, m_outer=m2)


def pout_1_closed(alpha):
    """eq 5"""
    p21 = pout_21_closed(alpha)
    p11 = pout_11_closed(alpha)
    return p21 + (1.0 - p21) * p11


def pout_2_closed(alpha):
    """eq 10"""
    p21 = pout_21_closed(alpha)
    p11 = pout_11_closed(alpha)
    p22 = pout_22_closed(alpha)
    return p21 + (1.0 - p21) * p11 + (1.0 - p21) * (1.0 - p11) * p22


# ============================================================================
# Monte Carlo validation (Rayleigh / Nakagami-m via Gamma)
# ============================================================================
def monte_carlo(n_alpha=200, N_mc=300_000, seed=0):
    rng = np.random.default_rng(seed)
    # |ĥ_i|² ~ Gamma(shape=m_i, scale=Ω̂_i/m_i) — for m=1 this is Exponential(Ω̂_i)
    h1_sq = rng.gamma(shape=m1, scale=Omega1_hat / m1, size=N_mc)
    h2_sq = rng.gamma(shape=m2, scale=Omega2_hat / m2, size=N_mc)

    alphas = np.linspace(0.001, 0.999, n_alpha)
    pout1, pout2 = np.zeros_like(alphas), np.zeros_like(alphas)
    p21, p11, p22 = np.zeros_like(alphas), np.zeros_like(alphas), np.zeros_like(alphas)
    for i, a21 in enumerate(alphas):
        a22 = 1.0 - a21
        # SINRs (paper eqs 2, 3, 4)
        g21 = (h2_sq * rho2 * a21) / (
            h2_sq * rho2 * a22 + h1_sq * rho1
            + rho1 * Omega_h1e + rho2 * Omega_h2e + 1.0
        )
        g1 = (h1_sq * rho1) / (
            (h2_sq + Omega_h2e) * rho2 * (a22 + a21 * Xi2)
            + rho1 * Omega_h1e + 1.0
        )
        D1_term = rho2 * (a22 + a21 * Xi2)
        g22 = (h2_sq * rho2 * a22) / (
            h2_sq * rho2 * a21 * Xi2 + Omega_h2e * D1_term
            + (h1_sq + Omega_h1e) * rho1 * Xi1 + 1.0
        )
        e21 = g21 >= gth_21
        e1  = g1  >= gth_1
        e22 = g22 >= gth_22
        p21[i] = 1.0 - e21.mean()
        p11[i] = 1.0 - e1.mean()
        p22[i] = 1.0 - e22.mean()
        pout1[i] = 1.0 - (e21 & e1).mean()
        pout2[i] = 1.0 - (e21 & e1 & e22).mean()
    return dict(alphas=alphas,
                pout1=pout1, pout2=pout2,
                p21=p21, p11=p11, p22=p22)


# ============================================================================
# Driver
# ============================================================================
def main():
    n_alpha = 200
    alphas = np.linspace(0.001, 0.999, n_alpha)

    # Closed-form per α
    cf_pout1 = np.array([pout_1_closed(a) for a in alphas])
    cf_pout2 = np.array([pout_2_closed(a) for a in alphas])
    cf_p21   = np.array([pout_21_closed(a) for a in alphas])
    cf_p11   = np.array([pout_11_closed(a) for a in alphas])
    cf_p22   = np.array([pout_22_closed(a) for a in alphas])

    # Success probabilities (1 − P_out)
    psucc_1 = 1.0 - cf_pout1
    psucc_2 = 1.0 - cf_pout2

    # Monte Carlo validation
    mc = monte_carlo(n_alpha=n_alpha)
    mc_psucc_1 = 1.0 - mc["pout1"]
    mc_psucc_2 = 1.0 - mc["pout2"]

    # Mark our RL setup's feasible α range (the bracket the agent operates in)
    a_th, a_bar = feasible_alpha_range()

    # For reference: our analytical.success_probabilities (different formulation —
    # Theorem 1 of our SC-RSMA paper, not Karim's). Lets the reader compare.
    a_torch = torch.from_numpy(alphas).float()
    ours_p1, ours_p2 = our_success_probs(a_torch)
    ours_p1 = ours_p1.detach().numpy()
    ours_p2 = ours_p2.detach().numpy()

    # ---- plot ----
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0),
                             gridspec_kw={"wspace": 0.32})
    axL, axM, axR = axes

    # auto y-scale upper bound based on the highest visible curve
    y_top = max(psucc_1.max(), psucc_2.max(), mc_psucc_1.max(), mc_psucc_2.max()) * 1.25
    y_top = max(y_top, 0.05)

    # left: Karim 1 − P_out (the user's request) — zoomed y to actually see curves
    axL.plot(alphas, psucc_1, "-", color="tab:red", lw=2.2,
             label=r"$1 - P^{\mathrm{out}}_1$  (closed-form)")
    axL.plot(alphas, psucc_2, "-", color="tab:blue", lw=2.2,
             label=r"$1 - P^{\mathrm{out}}_2$  (closed-form)")
    axL.plot(alphas, mc_psucc_1, ".", color="tab:red", ms=4, alpha=0.45,
             label="MC $U_1$")
    axL.plot(alphas, mc_psucc_2, ".", color="tab:blue", ms=4, alpha=0.45,
             label="MC $U_2$")
    axL.axvspan(a_th, a_bar, color="gold", alpha=0.20,
                label=fr"feasible α ∈ [{a_th:.3f}, {a_bar:.3f}]")
    axL.set_xlabel(r"Power-split  $\alpha = \alpha_{2,1}$  ($\alpha_{2,2}=1-\alpha$)")
    axL.set_ylabel(r"Success probability  $1 - P^{\rm out}$  (Karim formula)")
    axL.set_xlim(0, 1); axL.set_ylim(-y_top * 0.05, y_top)
    axL.grid(True, alpha=0.3, ls=":")
    axL.legend(loc="best", framealpha=0.95, fontsize=8.5)
    axL.set_title("(a) Karim closed-form per-user", loc="left", fontsize=10.5)

    # middle: per-stream decode success (Karim)
    axM.plot(alphas, 1.0 - cf_p21, "-", color="0.30", lw=1.8,
             label=r"$1 - P^{\rm out}_{2,1}$ (decode $s_{2,1}$)")
    axM.plot(alphas, 1.0 - cf_p11, "-", color="tab:green", lw=1.8,
             label=r"$1 - P^{\rm out}_{1,1}$ (decode $s_1$)")
    axM.plot(alphas, 1.0 - cf_p22, "-", color="tab:purple", lw=1.8,
             label=r"$1 - P^{\rm out}_{2,2}$ (decode $s_{2,2}$)")
    axM.axvspan(a_th, a_bar, color="gold", alpha=0.20)
    axM.set_xlabel(r"Power-split  $\alpha$")
    axM.set_ylabel("Per-stream decode success (Karim)")
    axM.set_xlim(0, 1); axM.set_ylim(-0.02, 1.05)
    axM.grid(True, alpha=0.3, ls=":")
    axM.legend(loc="best", framealpha=0.95, fontsize=8.5)
    axM.set_title("(b) Karim per-stream", loc="left", fontsize=10.5)

    # right: our analytical.py vs Karim (per-user) — for sanity / comparison
    axR.plot(alphas, psucc_1, "-",  color="tab:red",  lw=1.6,
             label=r"Karim  $1-P^{\rm out}_1$")
    axR.plot(alphas, psucc_2, "-",  color="tab:blue", lw=1.6,
             label=r"Karim  $1-P^{\rm out}_2$")
    axR.plot(alphas, ours_p1, "--", color="tab:red",  lw=1.6,
             label=r"Ours (Thm 1)  $p_{s,1}$")
    axR.plot(alphas, ours_p2, "--", color="tab:blue", lw=1.6,
             label=r"Ours (Thm 1)  $p_{s,2}$")
    axR.axvspan(a_th, a_bar, color="gold", alpha=0.20)
    axR.set_xlabel(r"Power-split  $\alpha$")
    axR.set_ylabel("Success probability")
    axR.set_xlim(0, 1); axR.set_ylim(-0.02, 1.05)
    axR.grid(True, alpha=0.3, ls=":")
    axR.legend(loc="best", framealpha=0.95, fontsize=8.5)
    axR.set_title("(c) Karim vs our Thm 1 formula", loc="left", fontsize=10.5)

    rho1_dB = 10 * math.log10(rho1)
    rho2_dB = 10 * math.log10(rho2)
    fig.suptitle(
        f"Uplink RSMA success probability vs α  "
        f"(Nakagami $m_1$={m1}, $m_2$={m2}; "
        f"$\\rho_1$={rho1_dB:.1f} dB, $\\rho_2$={rho2_dB:.1f} dB; "
        f"$\\Xi_1$={Xi1}, $\\Xi_2$={Xi2}; "
        f"$\\gamma_{{\\rm th}}$={cfg.GAMMA_TH_DB:.1f} dB shared)",
        fontsize=11.5, y=1.02,
    )
    fig.tight_layout()

    out_png  = "/home/ics-5/project_cff/code/psucc_uplink_rsma.png"
    out_xlsx = out_png.replace(".png", ".xlsx")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
        pd.DataFrame({
            "alpha":          alphas,
            "1-Pout_1 (CF)":  psucc_1,
            "1-Pout_2 (CF)":  psucc_2,
            "1-Pout_1 (MC)":  mc_psucc_1,
            "1-Pout_2 (MC)":  mc_psucc_2,
            "1-Pout_21 (CF)": 1.0 - cf_p21,
            "1-Pout_11 (CF)": 1.0 - cf_p11,
            "1-Pout_22 (CF)": 1.0 - cf_p22,
        }).to_excel(xw, sheet_name="psucc_vs_alpha", index=False)
        pd.DataFrame({
            "param": ["P1[W]", "P2[W]", "sigma2[W]",
                      "rho1[dB]", "rho2[dB]",
                      "Omega1_hat", "Omega2_hat",
                      "Omega_h1e", "Omega_h2e",
                      "Xi1(=kappa1)", "Xi2(=kappa2)",
                      "m1", "m2",
                      "GAMMA_TH(linear)", "GAMMA_TH[dB]",
                      "alpha_th(feasible)", "alpha_bar(feasible)"],
            "value": [P1, P2, sigma2, rho1_dB, rho2_dB,
                      Omega1_hat, Omega2_hat, Omega_h1e, Omega_h2e,
                      Xi1, Xi2, m1, m2,
                      GAMMA_TH, cfg.GAMMA_TH_DB,
                      a_th, a_bar],
        }).to_excel(xw, sheet_name="metadata", index=False)

    print(f"saved: {out_png}")
    print(f"       {out_xlsx}")
    print()
    print(f"ρ_1 = {rho1_dB:.2f} dB,  ρ_2 = {rho2_dB:.2f} dB")
    print(f"γ_th = {cfg.GAMMA_TH_DB:.1f} dB (shared across 3 streams)")
    print(f"feasible α: [{a_th:.4f}, {a_bar:.4f}]  ← our RL agent operates here")
    print()
    # report values at our agent's converged α=0.951 (from latest GPU run)
    a_rl = 0.951
    i_rl = int(np.argmin(np.abs(alphas - a_rl)))
    print(f"At α = {alphas[i_rl]:.3f} (≈ our RL converged):")
    print(f"  1 - P_out_1  = {psucc_1[i_rl]:.4f}")
    print(f"  1 - P_out_2  = {psucc_2[i_rl]:.4f}")
    print(f"  max 1-P_out_1 over α: {psucc_1.max():.4f} at α={alphas[np.argmax(psucc_1)]:.3f}")
    print(f"  max 1-P_out_2 over α: {psucc_2.max():.4f} at α={alphas[np.argmax(psucc_2)]:.3f}")


if __name__ == "__main__":
    main()
