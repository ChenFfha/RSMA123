"""
linearization.py -- Time-varying linearization of 7-DOF Franka Panda dynamics.

Equations:
  (eq 39)  M(q) q_ddot + C(q,qdot) qdot + g(q) = tau
  State x = [q; qdot] in R^14
  A_c = [[0, I7], [-M_inv*G_t, -M_inv*C_t]]
  B_c = [[0], [M_inv]]
  A(t) = expm(A_c * Ts)
  B(t) = A_c^{-1} * (A(t) - I) * B_c
  Ts = 5 ms
"""

import torch
import numpy as np

try:
    import mujoco
    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False

import config as cfg


def _gravity_jacobian_fd(model, data, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Finite-difference approximation of dg/dq (gravity Jacobian), shape (nv, nv).
    """
    nv = model.nv
    G = np.zeros((nv, nv), dtype=np.float64)
    q0 = q.copy()
    for i in range(nv):
        # perturb +
        data.qpos[:nv] = q0.copy()
        data.qpos[i] += eps
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        g_plus = data.qfrc_bias[:nv].copy()  # qfrc_bias includes gravity + Coriolis at qvel=0 => gravity

        # perturb -
        data.qpos[:nv] = q0.copy()
        data.qpos[i] -= eps
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        g_minus = data.qfrc_bias[:nv].copy()

        G[:, i] = (g_plus - g_minus) / (2.0 * eps)

    # restore
    data.qpos[:nv] = q0
    return G


def linearize_mujoco(
    model,
    data,
    q: np.ndarray,
    qdot: np.ndarray,
    Ts: float = cfg.TS,
) -> tuple:
    """
    Compute time-varying A(t), B(t) from MuJoCo at operating point (q, qdot).

    Returns:
        A_d: np.ndarray (2*nv, 2*nv) -- discrete-time state matrix
        B_d: np.ndarray (2*nv, nv)   -- discrete-time input matrix
    """
    nv = model.nv  # should be 7 for Franka

    # Set state
    data.qpos[:nv] = q
    data.qvel[:nv] = qdot
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)

    # Inertia matrix M(q)
    M = np.zeros((nv, nv), dtype=np.float64)
    mujoco.mj_fullM(model, M, data.qM)
    M_inv = np.linalg.inv(M)

    # Coriolis matrix approximation from qfrc_bias at current (q, qdot)
    # qfrc_bias = C(q,qdot)*qdot + g(q)
    # We get C_t by: (qfrc_bias - g(q)) / qdot  (diagonal approx for C*qdot term)
    # For proper Coriolis, use finite differences
    data.qvel[:nv] = qdot
    mujoco.mj_forward(model, data)
    bias_full = data.qfrc_bias[:nv].copy()

    data.qvel[:nv] = 0.0
    mujoco.mj_forward(model, data)
    grav = data.qfrc_bias[:nv].copy()

    # Coriolis torque = bias_full - grav = C(q,qdot)*qdot
    coriolis_torque = bias_full - grav

    # Finite-difference Coriolis matrix C_t: C_t * qdot ≈ coriolis_torque
    # Use FD for proper matrix
    eps_fd = 1e-6
    C_t = np.zeros((nv, nv), dtype=np.float64)
    for j in range(nv):
        qd_p = qdot.copy()
        qd_p[j] += eps_fd
        data.qpos[:nv] = q
        data.qvel[:nv] = qd_p
        mujoco.mj_forward(model, data)
        bias_p = data.qfrc_bias[:nv].copy()

        qd_m = qdot.copy()
        qd_m[j] -= eps_fd
        data.qvel[:nv] = qd_m
        mujoco.mj_forward(model, data)
        bias_m = data.qfrc_bias[:nv].copy()

        C_t[:, j] = (bias_p - bias_m) / (2.0 * eps_fd)

    # Subtract gravity Jacobian contribution
    G_t = _gravity_jacobian_fd(model, data, q)

    # Restore
    data.qpos[:nv] = q
    data.qvel[:nv] = qdot
    mujoco.mj_forward(model, data)

    # Continuous-time state-space matrices
    # A_c = [[0, I], [-M_inv @ G_t, -M_inv @ C_t]]
    Dx = 2 * nv
    A_c = np.zeros((Dx, Dx), dtype=np.float64)
    A_c[:nv, nv:] = np.eye(nv)
    A_c[nv:, :nv] = -M_inv @ G_t
    A_c[nv:, nv:] = -M_inv @ C_t

    # B_c = [[0], [M_inv]]
    B_c = np.zeros((Dx, nv), dtype=np.float64)
    B_c[nv:, :] = M_inv

    # Discretize via matrix exponential
    # A_d = expm(A_c * Ts)
    from scipy.linalg import expm
    A_d = expm(A_c * Ts)

    # B_d = A_c^{-1} (A_d - I) B_c
    try:
        A_c_inv = np.linalg.inv(A_c)
        B_d = A_c_inv @ (A_d - np.eye(Dx)) @ B_c
    except np.linalg.LinAlgError:
        # Fallback: Euler approximation
        B_d = Ts * B_c

    return A_d, B_d


def linearize_placeholder(
    q: np.ndarray,
    qdot: np.ndarray,
    Ts: float = cfg.TS,
) -> tuple:
    """
    Placeholder linearization when MuJoCo is unavailable.
    Generates a stable random linearized system of the correct dimensions.
    """
    nv = cfg.DU  # 7
    Dx = cfg.DX  # 14

    # Simple double-integrator + coupling
    A_c = np.zeros((Dx, Dx), dtype=np.float64)
    A_c[:nv, nv:] = np.eye(nv)
    # Light damping and stiffness
    A_c[nv:, :nv] = -0.5 * np.eye(nv)
    A_c[nv:, nv:] = -1.0 * np.eye(nv)

    B_c = np.zeros((Dx, nv), dtype=np.float64)
    B_c[nv:, :] = np.eye(nv)

    from scipy.linalg import expm
    A_d = expm(A_c * Ts)
    try:
        A_c_inv = np.linalg.inv(A_c)
        B_d = A_c_inv @ (A_d - np.eye(Dx)) @ B_c
    except np.linalg.LinAlgError:
        B_d = Ts * B_c

    return A_d, B_d


def linearize(
    q: np.ndarray,
    qdot: np.ndarray,
    model=None,
    data=None,
    Ts: float = cfg.TS,
) -> tuple:
    """
    Dispatch: use MuJoCo if available, else placeholder.
    Returns torch tensors (A_d, B_d) as float64.
    """
    if HAS_MUJOCO and model is not None and data is not None:
        A_d, B_d = linearize_mujoco(model, data, q, qdot, Ts)
    else:
        A_d, B_d = linearize_placeholder(q, qdot, Ts)

    A_d_t = torch.from_numpy(A_d).float()
    B_d_t = torch.from_numpy(B_d).float()
    return A_d_t, B_d_t


# ========================================================================
# Per-plant linearisation via mjd_transitionFD on a shared multi-arm sim.
# ========================================================================
def linearize_panda_plant(
    model,
    data,
    qadr: np.ndarray,
    vadr: np.ndarray,
    actids: np.ndarray,
    eps: float = 1e-6,
    flg_centered: int = 0,
) -> tuple:
    """Per-plant discrete-time (A, B) extracted from a shared multi-plant sim.

    Uses MuJoCo's `mjd_transitionFD` to compute the full-sim state-transition
    Jacobians, then slices rows/columns belonging to ONE plant's 7-DOF arm:
      state_idx   = [qadr, nv + vadr]     (14 = 7 position + 7 velocity)
      action_idx  = [actids]              (7 actuators for that arm)

    Physical validity: the two Panda arms are on disjoint kinematic trees
    (no contact, no tendon coupling), so the off-block elements in A / B
    that mix plants are ~0 to machine precision. Slicing the per-plant block
    is therefore equivalent to linearising a single arm -- but we get the
    correct M(q), C(q,qdot), gravity terms for the present configuration.

    Snapshots qpos/qvel/ctrl/act/time around the FD sweep so the caller sees
    no side-effect on the underlying `MjData`.

    Args:
        model, data: shared mujoco.MjModel / MjData.
        qadr:  (7,) qpos addresses for the plant's arm joints.
        vadr:  (7,) qvel (= dofadr) addresses for the plant's arm joints.
        actids:(7,) actuator ids for the plant.
        eps, flg_centered: forwarded to mjd_transitionFD.

    Returns:
        (A_d, B_d) as float32 torch tensors of shape (14, 14) and (14, 7).
        Linearisation is DISCRETE-time over model.opt.timestep -- caller
        should configure the XML timestep to match cfg.TS.
    """
    if not HAS_MUJOCO:
        A_np, B_np = linearize_placeholder(None, None)
        return torch.from_numpy(A_np).float(), torch.from_numpy(B_np).float()

    nv = model.nv
    nu = model.nu

    # Snapshot so FD sweep is side-effect-free for the caller.
    qpos_save = data.qpos.copy()
    qvel_save = data.qvel.copy()
    ctrl_save = data.ctrl.copy()
    has_act = data.act is not None and data.act.size > 0
    act_save = data.act.copy() if has_act else None
    time_save = float(data.time)

    try:
        # Linearise about u = 0: the stability constraint assumes x_{t+1} ≈
        # A x_t + B u_t around the zero-input equilibrium.
        data.ctrl[:] = 0.0
        mujoco.mj_forward(model, data)

        A_full = np.zeros((2 * nv, 2 * nv), dtype=np.float64)
        B_full = np.zeros((2 * nv, nu),    dtype=np.float64)
        mujoco.mjd_transitionFD(
            model, data, eps, flg_centered,
            A_full, B_full, None, None,
        )
    finally:
        data.qpos[:] = qpos_save
        data.qvel[:] = qvel_save
        data.ctrl[:] = ctrl_save
        if act_save is not None:
            data.act[:] = act_save
        data.time = time_save
        mujoco.mj_forward(model, data)

    q_idx = np.asarray(qadr, dtype=np.int64)
    v_idx = np.asarray(vadr, dtype=np.int64)
    a_idx = np.asarray(actids, dtype=np.int64)
    state_idx = np.concatenate([q_idx, nv + v_idx])

    A_pp = A_full[np.ix_(state_idx, state_idx)]
    B_pp = B_full[np.ix_(state_idx, a_idx)]

    return (torch.from_numpy(A_pp).float(),
            torch.from_numpy(B_pp).float())


# ========================================================================
# Discrete-time LQR baseline for the diagonal-PD-residual actor (2026-05-23)
# ========================================================================
def solve_dlqr(A: np.ndarray, B: np.ndarray,
               Q: np.ndarray, R: np.ndarray,
               reg: float = None) -> np.ndarray:
    """Solve discrete-time LQR  u_k = −K x_k  minimizing
       Σ (x^T Q x + u^T R u)   subject to   x_{k+1} = A x_k + B u_k.
    Returns:
        K : (Du, Dx) gain matrix such that the *applied feedback* is
            Φ_lqr = −K  (so u = −K·x = Φ_lqr·x), to plug directly into
            env's `τ = Φ_apply · e_pre` law.
    Uses scipy's Schur-based ARE solver; falls back to a small Q-regulariser
    if the solver fails on a degenerate (A, B) (e.g. near a joint singularity).
    """
    from scipy.linalg import solve_discrete_are
    if reg is None:
        reg = cfg.LQR_REG
    try:
        P = solve_discrete_are(A, B, Q, R)
    except Exception:
        # Add εI to Q and retry — covers cases where Q is too small or (A,B)
        # is uncontrollable in numerical precision.
        P = solve_discrete_are(A, B, Q + reg * np.eye(Q.shape[0]), R)
    # K = (R + Bᵀ P B)⁻¹ Bᵀ P A
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K


def solve_dlqr_phi(A: np.ndarray, B: np.ndarray,
                   Q: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Convenience wrapper that returns Φ_lqr = −K directly (the form
    env.step expects: u = Φ_lqr · e). Same shape as the actor's old
    Φ output: (Du, Dx)."""
    return -solve_dlqr(A, B, Q, R)
