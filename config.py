"""
config.py -- All system parameters from Table I and 3GPP InF-SL model.

References correspond to equation numbers in the paper:
  "Semantic Communication-Control Co-design over RSMA-Enabled
   Uplink SISO for Distributed Industrial Plants"
"""

import numpy as np

# ========================================================================
# Communication parameters (Table I, updated: 1 RB, M=1 group)
# ========================================================================
FC_GHZ = 3.5                        # carrier frequency [GHz]
M_GROUPS = 1                        # one group with two plants
SCS_HZ = 30e3                       # subcarrier spacing (5G NR numerology mu=1, informational)
N_SUBCARRIERS_PER_RB = 12           # 1 RB = 12 subcarriers (informational)
B_HZ = 300e3                        # per-group uplink bandwidth [Hz]
B_TOTAL_HZ = B_HZ * M_GROUPS        # total system bandwidth

P_MAX_DBM = 20.0                    # max transmit power per plant [dBm]
P_MAX_W = 1e-3 * 10 ** (P_MAX_DBM / 10.0)  # convert to watts

SIGMA2_DBM = -119.2                 # noise power [dBm] (kTB at T=290K, B=300 kHz)
SIGMA2_W = 1e-3 * 10 ** (SIGMA2_DBM / 10.0)

D1_M = 5.0                         # distance of U1 to C-PLC [m]
D2_M = 15.0                        # distance of U2 to C-PLC [m]

N_P = 32                            # pilot sequence length N_{p,i} (Table I)
# SIC residual factors. κ1 = residual after cancelling s_{1,1} (the FIRST,
# hardest cancellation, performed under the most interference); κ2 = residual
# after cancelling s_2 (later, cleaner). Stage-dependent SIC residual (κ1 > κ2)
# is physical and matches the asymmetric-SIC treatment of [Karim et al., WCL
# 2025] (their Ξ1 ≠ Ξ2). It is also REQUIRED for p_{s,1} to have a genuine
# interior maximum: with κ1 = κ2 one can show α_max = 1/(1+γth·κ1) > α_c for all
# κ < 1, so ᾱ = α_c (U2's feasibility) cuts the window off while p_{s,1} is still
# rising → the maximiser is pinned to the upper boundary. κ1 > κ2 lowers α_max
# below α_c, so p_{s,1} turns over (s_{1,2} starves) strictly inside (α_th, ᾱ).
KAPPA1 = 0.05                       # SIC residual after cancelling s_{1,1}
KAPPA2 = 0.02                       # SIC residual after cancelling s_2
GAMMA_TH_DB = 0.0                   # SINR threshold [dB]
GAMMA_TH = 10 ** (GAMMA_TH_DB / 10.0)  # linear ≈ 2.0

T_MAX_S = 2e-3                      # max control-loop latency [s]
T_PROC_S = 0.5e-3                   # processing delay [s]
L_MAX = int(np.floor((T_MAX_S - T_PROC_S) * B_HZ))  # eq (46); = 450 at B=300 kHz

# Nakagami shape  (m1 = m2 = 1 => Rayleigh)
M_SHAPE_1 = 1
M_SHAPE_2 = 1

# ========================================================================
# Path loss -- 3GPP InF-SL  (eq 46)
# PL(d) [dB] = 31.84 + 21.50 * log10(d) + 19.00 * log10(fc)
# ========================================================================
def path_loss_db(d_m: float) -> float:
    return 31.84 + 21.50 * np.log10(d_m) + 19.00 * np.log10(FC_GHZ)

PL1_DB = path_loss_db(D1_M)
PL2_DB = path_loss_db(D2_M)

# Large-scale path-loss gain  β_i = 10^{-PL_i/10}   (linear)
BETA1 = 10 ** (-PL1_DB / 10.0)
BETA2 = 10 ** (-PL2_DB / 10.0)

# Effective received transmit power  P_i = P_tx · β_i.
# Paper eq (9) normalises the small-scale channel to unit variance, so the
# path-loss gain must be absorbed into the effective transmit power used in
# the SINR expressions (eqs 13-15); this keeps ĥ_i ∈ CN(0, Ω̂_i) with Ω̂_i ≤ 1
# while signal power P_i · |ĥ_i|² still carries the β_i path-loss attenuation.
P1 = P_MAX_W * BETA1
P2 = P_MAX_W * BETA2

# Pilot-phase received SNR  γ̄_{p,i} = P_i / σ²  (Section II-A.1).
GAMMA_BAR_P_1 = P1 / SIGMA2_W
GAMMA_BAR_P_2 = P2 / SIGMA2_W

# MMSE CSI estimation variances (paper eq 9, normalised: Ω̂_i + Ω_{i,e} = 1):
#   Ω_{i,e}  = 1 / (1 + γ̄_{p,i} · N_{p,i})
#   Ω̂_i     = 1 − Ω_{i,e}
#
# Irreducible CSI-error floor (NMSE floor). At this scenario's link SNR
# (γ̄_{p,1} ≈ 82 dB at d1 = 5 m, 300 kHz noise BW), the noise-limited MMSE
# variance 1/(1+γ̄_p·N_p) ≈ 1e-10 — i.e. effectively PERFECT CSI. That makes
# the channel-estimation-error terms (Ω_{i,e}) vanish, collapses the three
# SIC-phase SINRs onto the same geometry, and forces p_{s,1} ≡ p_{s,2}
# exactly (verified: max|p_s1−p_s2| = 0 across the whole feasible α window).
# Physically, estimation accuracy does NOT improve without bound at high SNR:
# hardware impairments (phase noise, IQ imbalance, finite ADC) and channel
# aging / Doppler impose an irreducible error floor. We model it as a
# normalised-MSE floor of −15 dB (≈ 0.03), which (i) lies in the 3GPP TR 38.901
# practical channel-estimation NMSE range (−10…−20 dB), and (ii) is consistent
# with the finite estimation-quality parameter δ ∈ [0.2, 0.9] swept in the
# imperfect-CSI uplink-RSMA model of [Karim et al., IEEE WCL 2025] (our ref).
# Restoring a finite Ω_{i,e} is what makes the imperfect-CSI contribution of
# Theorem 1 actually visible and separates p_{s,1} (U1, splitter — needs both
# sub-streams) from p_{s,2} (U2, non-splitter).
OMEGA_E_FLOOR = 0.03
OMEGA1_E   = max(1.0 / (1.0 + GAMMA_BAR_P_1 * N_P), OMEGA_E_FLOOR)
OMEGA2_E   = max(1.0 / (1.0 + GAMMA_BAR_P_2 * N_P), OMEGA_E_FLOOR)
OMEGA1_HAT = 1.0 - OMEGA1_E
OMEGA2_HAT = 1.0 - OMEGA2_E

# Rayleigh rate parameters  λ_i = 1 / Ω̂_i   (Theorem 1)
LAMBDA1 = 1.0 / OMEGA1_HAT
LAMBDA2 = 1.0 / OMEGA2_HAT

# ========================================================================
# Semantic parameters (Table I)
# ========================================================================
Q = 384                             # semantic feature dim = Theia ViT-Small hidden dim (no projection)
# Theia ViT-Small with patch16-224 yields 14×14 = 196 spatial tokens.
# Kept as config so measure_I / runtime entropy can reshape (B, 196, Q) -> (B, 14, 14, Q).
THEIA_HF = 14                       # token grid height
THEIA_WF = 14                       # token grid width
# 2D entropy (eq 12) knobs.
I_N_BINS = 8                        # 8×8 = 64 joint-histogram cells per channel
I_NEIGHBORHOOD = 3                  # 3×3 neighborhood-mean kernel (reflect padded)
# Q1 is NOT pre-specified: learned by the IB splitter as Q1 = ||m*||_0.
# These are nominal placeholders used only by smoke tests / fresh init
# before a pre-trained mask is loaded; runtime code reads Q1_learned
# from the IB checkpoint and overrides accordingly.
Q1_NOMINAL = 96
Q1 = Q1_NOMINAL                     # placeholder; overwritten at load time
Q2 = Q - Q1                         # placeholder; Q2 = Q - Q1_learned after load

# (PHI_MIN and DELTA_0 intentionally removed: the paper's eq (12) novelty
# factor has been replaced by a direct per-slot semantic information
# I_i(t) = H(s_i(t)) computed at runtime in channel_model.compute_I_per_slot.
# See environment.py for the EMA-smoothed online estimate.)
EPSILON_TH = 0.85                   # legacy similarity threshold (unused now
                                    # that tx-mode is scheduled, kept for
                                    # back-compat with plotting scripts).

# ----- Scheduled differential transmission -----
# The original paper's mode decision was SINR-driven (eq 26). We replace it
# with a deterministic period: every REF_PERIOD-th slot sends the full
# semantic vector (d=1, reference), the remaining slots send the residual
# Δs (d=0, differential). This matches typical WNCS scheduling practice
# (periodic keyframes + residual updates) and lets the receiver-side
# accumulator resync on a known cadence.
REF_PERIOD = 50                     # 1 ref slot every 50 slots

# Gompertz semantic similarity  (eq 16, asymmetric-S variant)
#   epsilon(gamma_dB) = A1 + (A2 - A1) * exp(-B * exp(-C * gamma_dB))
#
# Gompertz was chosen over symmetric logistic because our measured
# eps(gamma) on Theia features shows fast rise followed by slow
# saturation -- an asymmetric shape the logistic couldn't match as
# tightly. Bounded in [A1, A2] so runtime lookup is always in-range.
# THREE fits per sub-stream (Eq (16)'s "single fidelity function per
# sub-stream suffices" -- ref and diff share one curve because power
# norm equalises channel statistics). Stream key is "11" / "12" / "2".
#
# Values below are from fit_eps_vs_L.py (L=450, centered cos on ref-mode
# Theia features, SNR_train=[-10,25] dB). Rewritten in-place by
# fit_eps_vs_L.py --update_config.
EPSILON_PARAMS = {
    "11":  {"A1": 0.000000, "A2": 0.988615, "B": 0.004613, "C": 0.300210},
    "12":  {"A1": 0.000000, "A2": 0.955192, "B": 0.007327, "C": 0.276008},
    "2":   {"A1": 0.000000, "A2": 0.961453, "B": 0.008834, "C": 0.267040},
}
# Legacy aliases: single-curve references for old plot scripts.
A1_EPS = EPSILON_PARAMS["2"]["A1"]
A2_EPS = EPSILON_PARAMS["2"]["A2"]
B_EPS  = EPSILON_PARAMS["2"]["B"]
C_EPS  = EPSILON_PARAMS["2"]["C"]

# Baseline semantic information  (fallback / sanity-check constants only;
# the runtime semantic rate uses the per-slot I_i(t) computed by
# channel_model.compute_I_per_slot, NOT these constants.  They are kept
# as reasonable initial values for SemanticInfoEMA and for unit tests.)
I1_NOMINAL = 8.4005                # bits, 2D entropy H(FM) measured on Stage-1 data
I2_NOMINAL = 8.4005                # same encoder -> same baseline
# Legacy aliases (some offline scripts still reference I1/I2)
I1 = I1_NOMINAL
I2 = I2_NOMINAL
I1_1 = (Q1 / Q) * I1               # sub-stream share (informational only)
I1_2 = (Q2 / Q) * I1

# ========================================================================
# Control / MuJoCo parameters (Table I)
# ========================================================================
DX = 14                             # state dimension [q; dq]  (7-DOF)
DU = 7                              # control dimension (joint torques)
TS = 5e-3                           # control period [s] = 200 Hz
# Per-user convergence rates (Table I)
RHO_1 = 0.90                        # U1: precision insertion (strict)
RHO_2 = 0.98                        # U2: coarse pick-and-place (relaxed)

# Lyapunov matrix P_i = I_{Dx}
P_LYAP = np.eye(DX, dtype=np.float64)

# Per-user quadratic cost weights (Table I)
Q1_COST = 10.0 * np.eye(DX, dtype=np.float64)   # U1: high state cost
Q2_COST = 1.0 * np.eye(DX, dtype=np.float64)    # U2: low state cost
R1_COST = 0.05 * np.eye(DU, dtype=np.float64)   # U1: low control cost
                                                # (run-D bumped 0.01 → 0.05
                                                # so |u| is meaningfully
                                                # penalised; previously the
                                                # control-cost term was tiny
                                                # vs the state-cost term and
                                                # actor over-used torque.)
R2_COST = 0.3 * np.eye(DU, dtype=np.float64)    # U2: high control cost
                                                # (run-D bumped 0.1 → 0.3.)

# Task-completion tolerances. Per-plant ORI tolerance: U1 (insertion)
# needs full 6-DOF; U2 (pick-and-place) is reach-only so ORI tol = inf
# means "always passes" the orientation check.
#   task_done_i = (Δxyz_i < POS_TOL) AND (Δθ_i < ORI_TOL_i) AND (qdot_i < VEL_TOL)
TASK_POS_TOL   = 0.05  # meters  (5 cm), both plants
TASK_ORI_TOL_1 = 0.20  # rad   (~11°) — U1 strict
TASK_ORI_TOL_2 = float('inf')   # U2 is position-only (reach-style)
TASK_VEL_TOL   = 0.50  # rad/s   ("essentially stopped"), both plants

CAMERA_RES = (128, 128, 3)         # RGB camera resolution

# ========================================================================
# RL / training hyper-parameters (Table I)
# ========================================================================
N_EPISODES = 5000
EPISODE_LENGTH = 200
GAMMA_RL = 0.99                     # DrQ-v2 default. (Was 0.95 under DSAC-T to
                                    # cap critic overestimation; under DrQ-v2
                                    # the bounded reward + n-step targets keep
                                    # |Q*| well-conditioned without the cap.)
BETA_H_INIT = 0.2                   # [DEPRECATED — DSAC-T only] initial entropy coefficient (auto-tuned)
REPLAY_BUFFER_SIZE = int(1e6)
OMEGA_WEIGHT = 3.5                  # paper eq 48's ω. With un-normalised
                                    # R and J (no /B_HZ, no /J_SCALE), ω=3.5
                                    # makes R (≈5894) and ω·J (≈7000 at
                                    # J1+J2≈2000) comparable; user-selected
                                    # J-priority 54% / R 46% so the actor
                                    # learns joint tracking first, α second.

# Reward-stability knobs. Early training the policy outputs large Phi, which
# blows u = Phi @ x up, then J = e^T Q e + u^T R u explodes (we saw J2 ~ 6e4
# in train.log). These three bounds keep each reward term in O(1) so R, J, c
# compete on comparable scales and the critic target sigma stays finite.
#   PHI_SCALE : per-element bound on the policy's Phi output (tanh * scale).
#               Franka LQR gains are typically O(1-20); we give the policy
#               headroom of 5 per element.
#   U_CLIP    : post-Phi control torque clip in the env, defense-in-depth.
#               Franka joint torques saturate ~87 Nm (joints 1-4) and 12 Nm
#               (joints 5-7); 50 is a safe uniform cap.
#   J_SCALE   : divisor applied to (J1+J2) so the LQR cost enters the reward
#               in the same O(0.01-1) range as R_normalised.
#   J_CLIP_NORM : hard cap on the normalised J_total per step so an initial-
#               policy blow-up can't push reward to -1e5 in one sample.
PHI_SCALE = 8.0                     # run-H2: 20→8. At 20 the untrained Φ emitted
                                    # huge exploratory torques → uᵀRu blew J past
                                    # J_CLIP_NORM (saturated, bad gradient). 8 Nm/
                                    # rad still gives real authority but tames J.
U_CLIP = 87.0                       # legacy scalar cap [Nm] (kept for reference).
# Per-joint feedback-torque clip [Nm] = real Panda peak torques (joints 1-4: 87,
# joints 5-7: 12). Used instead of the scalar U_CLIP so J's uᵀRu does not count
# torque the distal joints physically cannot deliver (they only output ±12).
TORQUE_LIMITS = np.array([87., 87., 87., 87., 12., 12., 12.], dtype=np.float64)
J_SCALE = 3000.0                    # run-H4: 100→3000 so ω·J_normalised is O(1)
                                    # (was ~50/step, swamping everything). Brings
                                    # J into the same scale as the other terms.
J_CLIP_NORM = 100.0
# Soft output on the controller gain (run-I): instead of hard zero-order-hold
# of the torque under decode dropout (which freezes a stale, state-mismatched
# command and prevents the arm from settling), the APPLIED gain is an EMA of
# the policy's per-step Φ:   Φ_eff ← β·Φ_new + (1−β)·Φ_eff.  The torque is then
# recomputed every step from the live error (τ = Φ_eff·e), so it never freezes,
# and the per-step gain noise that whipsawed the arm is low-passed away.
# β small → heavy smoothing (more "previous"), β=1 → no smoothing (= raw policy).
#
# 2026-05-23: bumped 0.2 → 1.0 (effectively disabled). With β=0.2 the critic
# saw (s_t, action=Φ_new_t, r_t) in the buffer, but the env applied
# Φ_eff = 0.2·Φ_new + 0.8·Φ_prev — so the (action, reward) pair the critic
# learned was systematically mis-correlated (action shown was 5× the
# weight of what actually drove r). Now that the critic-side numerical
# fixes (REWARD_SCALE, MSE loss, no entropy bootstrap) are in, the
# whipsaw EMA was protecting against doesn't exist, and the mis-pairing
# is the dominant noise.
PHI_EMA_BETA = 1.0

# ========================================================================
# LQR baseline + diagonal-PD residual (2026-05-23)
# ========================================================================
# The paper's controller is τ = gFF + Φ·e where Φ ∈ ℝ⁷ˣ¹⁴ — a 98-dim
# matrix per plant, 197-dim action total. Smoke verified that an MLP actor
# cannot learn this 197-dim space within 5000 ep (stuck in "small Φ, low
# J" lazy optimum). Common RL-on-Franka recipes instead learn a low-dim
# parametrisation of Φ. We switch to:
#
#     Φ_apply_i = Φ_lqr_i + DELTA_SCALE · [diag(Kp_i) | diag(Kd_i)]
#
#     - Φ_lqr_i  : discrete-time LQR solution on (A_i, B_i, Q_i, R_i) at
#                  episode reset (computed once per episode in env.reset),
#                  gives a stable baseline controller.
#     - Kp_i, Kd_i : actor's diagonal PD residual, 7+7=14 dim per plant.
#                    Total action: α (1) + (Kp1, Kd1, Kp2, Kd2) (28) = 29.
#                    Down from 197 — 6.8× smaller search space.
#     - DELTA_SCALE : scales the residual; small enough that LQR baseline
#                     dominates initially, large enough that actor can
#                     meaningfully reshape Φ if needed.
DELTA_SCALE = 1.0
# tanh-squashed range for the actor's PD residual. Kp ∈ [−KP_BOUND, KP_BOUND],
# Kd ∈ [−KD_BOUND, KD_BOUND]. Conservative defaults so the LQR baseline
# stability is preserved (max |Φ_apply − Φ_lqr| per element is KP_BOUND for
# position rows, KD_BOUND for velocity rows). Compare with Franka's typical
# PD gains: joint stiffness 50–500 N·m/rad, damping 5–50 N·m·s/rad.
# 2026-06-01: re-loosened from 3/1 → 8/2 for the sparse + HER regime. With
# bounds 3/1 the actor + LQR baseline produced essentially a single
# trajectory (Δxyz_2 stuck at 0.40 for 500 ep), HER fake goals were all
# in that same narrow region, and the critic learned a flat Q ≈ -22
# everywhere — no learning signal. 8/2 gives max ‖δ‖ ≈ 21.8 ≈ 15 % of
# the LQR baseline norm (‖Φ_lqr‖≈140), enough for the actor to push the
# arm into diverse states (so HER relabel goals span more of state space)
# without the bang-bang collapse the original 20/5 bounds caused. The
# zero-init last layer of the actor still prevents launching at corners.
KP_BOUND = 8.0
KD_BOUND = 2.0
# Numerical regulariser for discrete-time ARE solve. Adds εI to Q before
# solve_discrete_are if it fails on a poorly-conditioned (A, B). Real
# Panda linearisation can produce A near-singular at certain joint poses.
LQR_REG = 1e-6

# Reward scaling — the only constant left for numerical convenience after
# reverting to paper eq 48's `R − ω·J − λ·c` (un-normalised). Per-step
# raw reward ≈ R − ω·J ≈ 5894 − 12460 = −6566 (ω=3.5, J1+J2≈3560
# empirically). REWARD_SCALE=5000 brings reward/step to ~-1.3, undiscounted
# Q to ~-130, so the MSE critic loss starts in O(10²) and the per-step
# critic gradient norm sits under the existing clip_grad_norm_=1.0 cap
# without saturating (smoke v6 ep10 critic_L=2370 with REWARD_SCALE=200
# showed the cap was choking critic learning at Q-target ≈-3300).
REWARD_SCALE = 5000.0
KP_LAG = 0.002                      # PID Lagrangian -- proportional
KI_LAG = 0.00002                    # integral
KD_LAG = 0.002                      # derivative
# Anti-windup + hard cap. Without these the integrator grows quadratically
# against a chronically violated constraint (we measured lam → 4e4 in 50 ep
# with c ≈ 0.9 throughout), and λ·c swamps every other reward term so the
# actor gets no usable signal. INTEGRAL_MAX clamps Σc per coord; LAMBDA_MAX
# is the final safety cap on λ regardless of PID contribution.
# Run-A diagnosis (5000 ep, May 9-10): with LAMBDA_MAX=50 the constraint
# penalty (λ·c ≈ 51/step) dominated J (9.5/step) and R (0.02/step) by 5×,
# and ζ stayed clamped at 1.0 the whole run, so Φ never received a usable
# gradient. Capping λ at 5 keeps the soft constraint visible without
# drowning the LQR / task-tracking signals.
PID_INTEGRAL_MAX = 100.0
LAMBDA_MAX = 5.0                    # run-G re-enables BOTH per-plant soft
                                    # constraints (λ1, λ2 on the per-plant
                                    # stability constraint c=[c1,c2]). Capped
                                    # at 5 per the run-A diagnosis above: 5
                                    # keeps λ·c visible without drowning the
                                    # LQR / task-tracking signals (50 did).
                                    # Re-enabled after run-C (LAMBDA_MAX=0)
                                    # diverged with no stability pressure.
# Warmup for the PID Lagrangian. When > 0, the first N episodes run with
# constraints OFF (lambda fixed at 0, integrator frozen) so the policy can
# learn a baseline R/LQR trade-off before the Lagrangian kicks in.
LAGRANGIAN_WARMUP_EPISODES = 0      # run-H3: λ active from episode 1 (no warmup),
                                    # per user request — learn a stability-aware
                                    # policy from the start instead of learning
                                    # R−ωJ first and getting disrupted at ep 100.

# Direct task-completion reward weights (extension to paper eq 48).
# The original reward (R_normalised − ω·J − λ·c) carries task tracking only
# implicitly via J = e_trk^T Q e_trk in joint space. Adding a dense
# end-effector cartesian/orientation penalty gives the actor a much
# clearer "drive Δxyz, Δθ → 0" gradient and is the key change in run-B
# that lets Φ actually learn.
#   reward += − W_TASK_POS · (||Δxyz_1|| + ||Δxyz_2||)
#            − W_TASK_ORI · (||Δθ_1||  + ||Δθ_2||)
# Scales chosen so this term is O(1-3)/step at episode start (Δxyz ≈ 0.4 m,
# Δθ ≈ 0.8 rad), comparable to ω·J_normalised and 5× λ·c after the fixes.
# Task-completion shaping disabled (2026-05-23). The paper's eq 48 is
# reward = R − ω·J − λ·c, with J already carrying the tracking-error
# signal via e_trk^T·Q·e_trk (joint-space, FK-aligned with the EE goal).
# The dense Cartesian task_term was added as shaping but ended up
# dominating reward 80-86% per step (verified ep10 of run after
# critic fix), drowning out R and J — actor ignored α and got
# stuck in a "small Φ, J small" lazy local optimum because the
# task_term gradient said "just don't make Δxyz worse" rather than
# "find the IK that drives EE to goal". Reverting to paper form.
W_TASK_POS = 0.0
W_TASK_ORI_1 = 0.0
W_TASK_ORI_2 = 0.0

# R_WEIGHT retired 2026-05-23. After reverting to paper eq 48 form
# (un-normalised R−ω·J), R enters reward at its physical bits/s value
# (≈ 5894), making OMEGA_WEIGHT alone sufficient to balance R against J.
# Left as 1.0 for back-compat (env.step and agent._analytical_reward
# multiply by it; setting to 1 makes the multiply a no-op).
R_WEIGHT = 1.0
# Update ratio: run 1 gradient step (critic+actor) every UPDATE_EVERY env
# steps. DrQ-v2 default = 2. (Was 5 under DSAC-T to amortise the 3rd
# entropy backward pass; DrQ-v2 has no entropy update so 2 is tractable.)
UPDATE_EVERY = 2
NU_CVAR = 0.1                       # [DEPRECATED — DSAC-T only] CVaR risk level

# IB splitter
# beta_IB is the knob that learns Q1: larger -> more coords retained.
# With scale-normalised compression (m.mean() in [0,1]), beta_IB is on
# the conventional IB/VIB scale [0.1, 10].
# Empirical (Theia ViT-Small, T = desired_goal + observation [13-d],
#   10000 epochs, K=5 seeds, intersection):
#   beta_IB = 0.5 -> Q1_core = 69   (canonical, matches paper's Q1=64)
BETA_IB = 0.5
GUMBEL_TAU_INIT = 1.0               # initial Gumbel temperature
GUMBEL_TAU_MIN = 0.03
SPLITTER_LR = 1e-3
SPLITTER_EPOCHS = 200
SPLITTER_BATCH = 256

# Actor / critic optimiser. History:
#   1e-4/1e-4 (drqv2 default): critic Q ran away to +23,000 by ep 1400
#   1e-4/3e-5 (3× slower critic): Q drift slowed but still reached +48
#                                  by ep 1000, ep_reward peak Rw=-5 at
#                                  ep 290 then degraded to -28.
#   1e-4/1e-5 (NOW, 10× slower critic): aims to make Q drift slow enough
#                                  that the ep-290 peak holds for the
#                                  full 5000 ep instead of being eaten.
ACTOR_LR = 1e-4
CRITIC_LR = 1e-5
ALPHA_LR = 3e-4                     # [DEPRECATED — DSAC-T only] entropy temp lr
# Target-network EMA. Halved (0.01 → 0.005) so target Q doesn't track the
# online critic so closely — gives the bootstrap fewer opportunities to
# self-reinforce growth.
TAU_TARGET = 0.005
BATCH_SIZE = 256
# Critic capacity. With 792-dim obs + 29-dim action + bounded but multi-
# component reward, hidden=512 (and earlier 1024) was big enough to
# memorise a biased Q estimate that drifts upward. Half it.
HIDDEN_DIM = 256

# ========================================================================
# DrQ-v2 specific hyper-parameters (2026-05-31)
# ========================================================================
# Migration from DSAC-T → DrQ-v2 to get the policy to converge under the
# RSMA protocol. The DSAC-T-specific knobs above (BETA_H_INIT, NU_CVAR,
# ALPHA_LR, KP_LAG / KI_LAG / KD_LAG, PID_INTEGRAL_MAX, LAMBDA_MAX,
# LAGRANGIAN_WARMUP_EPISODES, REWARD_SCALE, OMEGA_WEIGHT, R_WEIGHT,
# W_TASK_*) are kept commented as [DEPRECATED] for back-compat / rollback.

# N-step return for the critic target. DrQ-v2 default = 3.
NSTEP = 3

# Exploration noise schedule. Format: "linear(init, final, duration)" — the
# action-space std-dev linearly decays from `init` at step 0 to `final` at
# step ≥ `duration`. DrQ-v2 "easy" tasks use linear(1.0, 0.1, 100k); we
# extended to (0.2, 500k) because the original schedule had σ bottom out
# at 0.1 by ep 500, after which the deterministic-actor + slow-Q-drift
# feedback loop ate the ep-290 peak. Keeping σ ≥ 0.2 forever past the
# decay phase preserves exploration so the actor doesn't lock into a
# critic-misled local minimum.
STDDEV_SCHEDULE = "linear(1.0, 0.2, 500000)"
# Per-dim clip on the exploration noise (before adding to μ). Prevents
# rare large tail samples from kicking the actor into pathological actions.
STDDEV_CLIP = 0.3

# Number of env steps to collect with a uniformly-random policy before the
# trained actor takes over. DrQ-v2 default = 4000 frames; matches our
# default EPISODE_LENGTH=200 → 20 full episodes of random data.
NUM_SEED_STEPS = 4000

# ---- Reward shape ----
# "drqv2"  : bounded dense reward (Gaussian-kernel EE tracking + clipped R
#            term + small torque penalty). Per-step ∈ ~[-0.15, 1.5].
# "paper"  : original eq 48 form (R − ω·J − λ·c).
# "sparse" : 0/-1 goal-conditioned ("both EE within SPARSE_POS_TOL of target"
#            → 0 else -1). Drqv2 dense reward partially converged at ep 290
#            (Rw=-5, min Δxyz_2=0.05m) but degraded after σ decay due to
#            slow critic Q drift. Switching to sparse + HER replay (which
#            relabels failed trajectories with achieved-as-goal) sidesteps
#            the dense-shaping local optimum. R_comm / r_ctrl are dropped.
REWARD_STYLE = "drqv2"
# Gaussian kernel widths for the EE tracking reward. First widened
# 2026-05-31 from σ_pos=0.15, σ_ori_1=0.5 because those gave near-zero
# gradient at episode start (Δxyz_init ≈ 0.46 m → exp(-9.4) = 1e-4).
# Actor couldn't see any signal pulling it toward the goal and settled
# in a local optimum (Rw peaked at -13 then drifted back to -20 once
# exploration σ decayed). New σ values give 0.43-0.76 reward at start
# while still giving 1.0 at the goal — a usable gradient throughout.
R_TRACK_POS_SIGMA   = 0.5           # m;  d=0.46 → 0.43, d=0.15 → 0.91
R_TRACK_ORI_SIGMA_1 = 1.5           # rad; θ=0.78 → 0.76, θ=0.30 → 0.96
R_TRACK_ORI_SIGMA_2 = 1e6           # U2 reach-only → orientation factor ≡ 1
R_COMM_WEIGHT       = 0.5           # weight on clipped R_normalised
R_CTRL_WEIGHT       = 0.3           # weight on Σ(u/τ_max)² — bumped from
                                    # 0.05: at 0.05 the torque penalty was
                                    # too small (~0.06/step at ‖u‖=70) for
                                    # the actor to feel; raised to 0.3 so
                                    # saturating torques cost real reward.
# Stability-constraint penalty (paper eq 48's λ·c, fixed-weight — NOT the
# auto-adapted PID Lagrangian, which was the DSAC-T era critic-blowup
# culprit). Adds  −λ·(c_1 + c_2)  to the drqv2 reward where
#     c_i = max(0, ζ*_i(Φ) − p_s,i(α))   (controller demand vs channel
#                                          decode reliability).
# Without this, the converged policy locked α at 0.736 (no gradient on α)
# and ran ζ ≈ 0.99 against p_s ≈ 0.086 — c ≈ 0.9 each, theoretically
# unstable under paper's stability theorem. With λ=0.1 the per-step
# penalty caps around -0.17 at current c — comparable to half of r_track.
# Env dynamics unchanged: ctrl = bias + u is still applied every step
# regardless of decode success; the penalty is the only signal pushing
# actor to lower c.
LAMBDA_C_PENALTY    = 0.1

# Target-Q clamp (safety net against DDPG critic overestimation runaway).
# With reward ∈ [-0.7, 1.5] and γ=0.99, ep_len=200, the analytical Q
# range is [−61, +130]. Clamping target_Q to [TARGET_Q_MIN, TARGET_Q_MAX]
# adds 20-50% headroom and unconditionally breaks the feedback loop where
# Q drifts upward (target → predictions → target ↑↑). First run without
# this hit Q ≈ +23,000 by ep 1400 while true ep_reward ≈ -30.
TARGET_Q_MIN = -100.0
TARGET_Q_MAX =  200.0

# ---- HER (Hindsight Experience Replay), used only when REWARD_STYLE="sparse" ----
# Under sparse 0/-1 reward the actor sees almost no signal at random init
# (reward = -1 every step until both EE happen to reach goal — astronomically
# unlikely from random exploration). HER fixes this by, for each real
# transition, also storing K relabeled copies where the desired goal is
# replaced with an achieved-goal sampled from elsewhere in the same episode.
# Reward is recomputed under the fake goal — and by construction, several
# of those relabeled samples are "successes". The critic thus gets dense
# learning signal across the goal distribution.
HER_K = 4                              # # of relabeled samples per real one
HER_STRATEGY = "future"                # only "future" supported
SPARSE_POS_TOL = 0.05                  # m — both arms must be within this
                                       # of their target xyz for r=0
# Position-only HER: orientation is not relabeled, matching standard
# FetchReach practice. Obs[6,7,11:14,17:20] (Δθ subvectors and their norms)
# stay attached to the true desired orientation; only Δxyz parts get
# rewritten when HER replaces the desired goal.

# Override defaults for sparse mode:
#   NSTEP=1 — HER+n-step has subtle reward-aggregation pitfalls; stick to 1.
#   STDDEV_SCHEDULE — extend so exploration doesn't end prematurely.
#   TARGET_Q range — sparse Q ∈ [-(1-γ^200)/(1-γ), 0] ≈ [-86, 0] so tighten.
if REWARD_STYLE == "sparse":
    NSTEP            = 1
    STDDEV_SCHEDULE  = "linear(1.0, 0.2, 500000)"
    STDDEV_CLIP      = 0.3
    TARGET_Q_MIN     = -100.0
    TARGET_Q_MAX     =   1.0
