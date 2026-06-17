"""
environment.py -- RL environment wrapping MuJoCo + channel + semantics.

Implements the per-slot loop from Algorithm 1:
  1. Render camera -> Theia -> s_i(t)
  2. Compute novelty, epsilon, transmission mode
  3. Channel encode, superimpose (RSMA), add noise, SIC decode
  4. Soft fusion -> observation for RL agent
  5. Agent outputs (alpha, Phi1, Phi2)
  6. Compute analytical quantities (p_s, zeta*, R_k)
  7. Apply control u_i = Phi_i * x_i in MuJoCo
  8. Compute reward (eq 48)
"""

import math

import torch
import numpy as np
from typing import Dict, Tuple, Optional

import config as cfg
from channel_model import (
    sample_channel_pair,
    channel_gain,
    sinr_phase1,
    sinr_phase2,
    sinr_phase3,
    semantic_similarity,
    compute_I_per_slot,
    init_I_estimator_all,
    SemanticInfoEMA,
)
from analytical import (
    feasible_alpha_range,
    success_probabilities,
    stability_threshold,
    semantic_rate,
    epsilon_gamma,
)
from linearization import linearize, linearize_panda_plant, solve_dlqr_phi
from semantic import (
    TheiaEncoder,
    DifferentialTransmission,
    predict_semantic,
    preprocess_rgb,
)
from codec import SemanticCodecSet
from splitter import IBSplitter

try:
    import mujoco
    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False


class RSMAWNCSEnv:
    """
    RL environment for the RSMA-WNCS co-design problem.
    Wraps MuJoCo simulation, channel model, and semantic pipeline.
    """

    def __init__(
        self,
        mask_star: torch.Tensor,
        codec: SemanticCodecSet,
        device: torch.device = torch.device("cpu"),
        use_mujoco: bool = True,
        mujoco_xml_path: Optional[str] = None,
        stage1_features: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_real_theia: bool = True,
        cam_id_1: int = -1,
        cam_id_2: int = -1,
    ):
        self.device = device
        self.mask_star = mask_star.to(device)

        # Indices for splitting s1 into s_{1,1} and s_{1,2}
        self.top_idx = (mask_star > 0.5).nonzero(as_tuple=True)[0]
        self.bot_idx = (mask_star <= 0.5).nonzero(as_tuple=True)[0]

        # Semantic encoder (real Theia iff we also have a MuJoCo renderer to
        # feed it; otherwise fall back to the random placeholder so the
        # pipeline still runs in CI/no-network setups).
        self.use_real_theia = use_real_theia and use_mujoco and HAS_MUJOCO
        self.theia = TheiaEncoder(
            use_real=self.use_real_theia, device=device,
        ).to(device)
        self.cam_id_1 = cam_id_1
        self.cam_id_2 = cam_id_2

        # Channel codec
        self.codec = codec.to(device)

        # Differential transmission managers
        self.diff_tx = {1: DifferentialTransmission(), 2: DifferentialTransmission()}
        self.diff_tx[1].reset([1])
        self.diff_tx[2].reset([2])

        # Per-slot semantic-info smoother, one EMA per (sub-stream, mode) so
        # the reference and differential distributions don't mix. Keys:
        #   ("s11", "ref" | "diff"), ("s12", "ref" | "diff"), ("s2", "ref" | "diff")
        self.I_ema = {
            (stream, mode): SemanticInfoEMA(alpha=0.1)
            for stream in ("s11", "s12", "s2")
            for mode in ("ref", "diff")
        }

        # Sender-side previous RAW sub-stream values (for Δs when d=0).
        # Distinct from self.s{1,2}_prev which track reconstructed s_hat.
        self.s11_raw_prev = None
        self.s12_raw_prev = None
        self.s2_raw_prev = None

        # Sender-side previous TOKEN grids (used only by compute_I_per_slot
        # in diff mode so Δtokens = tokens(t) - tokens(t-1); keeping the full
        # (H, W, Q) grid means we split-after-diff, which is mathematically
        # equivalent to diff-after-split under a fixed top_idx/bot_idx).
        self.tokens_1_prev = None
        self.tokens_2_prev = None

        # Receiver-side per-sub-stream accumulators: in differential mode the
        # decoded residual gets added to these to reconstruct s_hat; in
        # reference mode they're overwritten with the fresh decode.
        self.s11_acc = None
        self.s12_acc = None
        self.s2_acc = None

        # Optional offline calibration of the 6 (m_edges, n_edges) pairs from
        # Stage-1 Theia tokens. `stage1_features` now expects 4-D tensors
        # (N, Hf, Wf, Q) -- flat (N, Q) samples no longer suffice because the
        # 2D entropy (eq 12) is defined on the spatial token grid.
        if stage1_features is not None:
            t1_stage1, t2_stage1 = stage1_features
            init_I_estimator_all(
                t1_stage1.to(device), t2_stage1.to(device),
                self.top_idx, self.bot_idx,
            )

        # Feasible alpha range
        self.alpha_th, self.alpha_bar = feasible_alpha_range()

        # MuJoCo
        self.use_mujoco = use_mujoco and HAS_MUJOCO
        self.mj_model = None
        self.mj_data = None
        self.mj_renderer = None
        # End-effector body ids (task-space error metric). Populated after XML
        # load; remain -1 in placeholder mode → EE error returns zeros.
        self.u1_ee_bid = -1
        self.u2_ee_bid = -1
        # Target EE poses (set in reset() once x_target_{1,2} are known).
        self.ee_tgt_xyz_1 = np.zeros(3)
        self.ee_tgt_R_1 = np.eye(3)
        self.ee_tgt_xyz_2 = np.zeros(3)
        self.ee_tgt_R_2 = np.eye(3)
        # Per-plant qpos/qvel slice addresses in the shared two-arm model.
        # 7-DOF arm joints only (fingers + box free-joint are kept in sim but
        # not exposed to the linearisation / Phi controller).
        self.u1_qadr = None
        self.u2_qadr = None
        self.u1_vadr = None
        self.u2_vadr = None
        if self.use_mujoco and mujoco_xml_path is not None:
            self.mj_model = mujoco.MjModel.from_xml_path(mujoco_xml_path)
            self.mj_data = mujoco.MjData(self.mj_model)
            # Resolve per-plant arm joint addresses via joint name.
            self.u1_qadr = self._joint_adr_list(
                [f"u1_joint{i}" for i in range(1, 8)])
            self.u2_qadr = self._joint_adr_list(
                [f"u2_joint{i}" for i in range(1, 8)])
            # qvel addresses (dofadr) for the same joints -- needed by
            # linearize_panda_plant to slice B-block rows correctly when the
            # shared model has mixed-DOF joints (e.g. the free-joint box adds
            # 6 qvel slots that make qvel indexing != qpos indexing).
            self.u1_vadr = self._joint_vadr_list(
                [f"u1_joint{i}" for i in range(1, 8)])
            self.u2_vadr = self._joint_vadr_list(
                [f"u2_joint{i}" for i in range(1, 8)])
            # Resolve camera ids (fallback to free camera -1 if missing).
            self.cam_id_1 = self._cam_id("cam_u1", fallback=cam_id_1)
            self.cam_id_2 = self._cam_id("cam_u2", fallback=cam_id_2)
            # Per-plant arm actuator ids (7 each), for targeted ctrl writes.
            self.u1_actids = self._actuator_ids(
                [f"u1_actuator{i}" for i in range(1, 8)])
            self.u2_actids = self._actuator_ids(
                [f"u2_actuator{i}" for i in range(1, 8)])
            if self.use_real_theia:
                # 224x224 matches Theia's training resolution.
                self.mj_renderer = mujoco.Renderer(self.mj_model, 224, 224)
            # Resolve EE body ids for the task-space error metric. If none of
            # the candidate names exist in the XML, fall back to -1 and print
            # a visible warning so the user knows to name a body (the agent
            # still trains, it just sees zeros for the EE error channels).
            self.u1_ee_bid, u1_ee_name = self._find_ee_body(1)
            self.u2_ee_bid, u2_ee_name = self._find_ee_body(2)
            if self.u1_ee_bid < 0 or self.u2_ee_bid < 0:
                print(f"[env] WARNING: EE body not found for "
                      f"{'u1 ' if self.u1_ee_bid<0 else ''}"
                      f"{'u2 ' if self.u2_ee_bid<0 else ''}"
                      f"(tried u{{1,2}}_hand / _link7 / _attachment / _ee / "
                      f"_tcp / panda{{1,2}}_hand). Task-space EE error will "
                      f"be reported as zero for the missing plant. Rename a "
                      f"body in your MuJoCo XML to enable task-space "
                      f"tracking.")
            else:
                print(f"[env] EE bodies: u1={u1_ee_name!r}, "
                      f"u2={u2_ee_name!r}")

        # State  (paper is SISO uplink, so x_i stays per-plant physical state
        # in R^14 = [q_i; q̇_i]; no antenna axis).
        self.t = 0
        self.x1 = np.zeros(cfg.DX, dtype=np.float64)
        self.x2 = np.zeros(cfg.DX, dtype=np.float64)
        # Per-plant targets — U1 (precision insertion) and U2 (coarse pick-
        # and-place) are distinct tasks (Table I), so each plant has its own
        # x*_i. Initialised to zeros; filled in reset().
        self.x_target_1 = np.zeros(cfg.DX, dtype=np.float64)
        self.x_target_2 = np.zeros(cfg.DX, dtype=np.float64)

        # Cached per-step quantities
        self.s1_prev = None
        self.s2_prev = None
        self.s1_hat = None
        self.s2_hat = None
        self.delta_hat_1 = None
        self.delta_hat_2 = None
        self.p_s1_prev = 0.5
        self.p_s2_prev = 0.5
        self.zeta1_prev = 0.5
        self.zeta2_prev = 0.5

        # Lyapunov matrix
        self.P_lyap = torch.from_numpy(cfg.P_LYAP).float().to(device)

    def _joint_adr_list(self, joint_names):
        """Return the qpos addresses of the named joints. Returns None if
        any name is missing (caller falls back to placeholder dynamics)."""
        adrs = []
        for n in joint_names:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)
            if jid < 0:
                return None
            adrs.append(int(self.mj_model.jnt_qposadr[jid]))
        return np.array(adrs, dtype=np.int64)

    def _joint_vadr_list(self, joint_names):
        """Return the qvel (dofadr) addresses of the named joints."""
        adrs = []
        for n in joint_names:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)
            if jid < 0:
                return None
            adrs.append(int(self.mj_model.jnt_dofadr[jid]))
        return np.array(adrs, dtype=np.int64)

    def _cam_id(self, name, fallback=-1):
        cid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        return int(cid) if cid >= 0 else int(fallback)

    def _actuator_ids(self, names):
        out = []
        for n in names:
            aid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            if aid < 0:
                return None
            out.append(int(aid))
        return np.array(out, dtype=np.int64)

    def _find_ee_body(self, plant_id: int):
        """Locate the end-effector body for u{plant_id}. Tries a list of common
        Franka naming conventions in priority order. Returns (body_id, name),
        or (-1, None) if none found (env then reports zero EE error).
        """
        candidates = [
            f"u{plant_id}_hand",
            f"u{plant_id}_link7",
            f"u{plant_id}_attachment",
            f"u{plant_id}_ee",
            f"u{plant_id}_tcp",
            f"panda{plant_id}_hand",
        ]
        for n in candidates:
            bid = mujoco.mj_name2id(
                self.mj_model, mujoco.mjtObj.mjOBJ_BODY, n,
            )
            if bid >= 0:
                return int(bid), n
        return -1, None

    @staticmethod
    def _rot_err_axisangle(R_tgt: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
        """Axis-angle vector of R_err = R_tgt · R_cur^T. Magnitude = rotation
        angle (rad), direction = rotation axis; bounded in (−π, π). Avoids
        Euler singularities and is the natural 3-d parameterisation of an
        orientation error for an RL observation."""
        R_err = R_tgt @ R_cur.T
        cos_theta = (np.trace(R_err) - 1.0) / 2.0
        cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
        theta = float(np.arccos(cos_theta))
        if theta < 1e-6:
            return np.zeros(3, dtype=np.float64)
        # Skew-symmetric part gives the axis up to a 2·sin(θ) factor.
        axis = np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ], dtype=np.float64) / (2.0 * np.sin(theta))
        return theta * axis

    def _compute_target_ee_pose(self, x_target: np.ndarray,
                                qadr, ee_bid: int):
        """Run forward kinematics on a temporary MjData so we don't perturb
        the live simulation. Returns (xyz, R_3x3). Falls back to
        (zeros, identity) in placeholder mode or if the EE body wasn't found."""
        if not (self.use_mujoco and self.mj_model is not None
                and qadr is not None and ee_bid >= 0):
            return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)
        tmp = mujoco.MjData(self.mj_model)
        tmp.qpos[qadr] = x_target[:cfg.DU]
        mujoco.mj_forward(self.mj_model, tmp)
        xpos = tmp.xpos[ee_bid].copy().astype(np.float64)
        xmat = tmp.xmat[ee_bid].reshape(3, 3).copy().astype(np.float64)
        return xpos, xmat

    def _current_ee_pose(self, plant_id: int):
        """Read the EE pose from the LIVE mj_data (post-mj_step). No extra FK."""
        if not (self.use_mujoco and self.mj_data is not None):
            return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)
        bid = self.u1_ee_bid if plant_id == 1 else self.u2_ee_bid
        if bid < 0:
            return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)
        xpos = self.mj_data.xpos[bid].copy().astype(np.float64)
        xmat = self.mj_data.xmat[bid].reshape(3, 3).copy().astype(np.float64)
        return xpos, xmat

    def get_ee_errors(self, plant_id: int):
        """Task-space tracking error: (Δxyz ∈ R³ [m], axisangle ∈ R³ [rad]).

        Public helper so train.py can read initial errors after env.reset(),
        and _build_observation / step can share one implementation.
        """
        xyz_cur, R_cur = self._current_ee_pose(plant_id)
        if plant_id == 1:
            xyz_tgt, R_tgt = self.ee_tgt_xyz_1, self.ee_tgt_R_1
        else:
            xyz_tgt, R_tgt = self.ee_tgt_xyz_2, self.ee_tgt_R_2
        e_pos = (xyz_cur - xyz_tgt).astype(np.float64)
        e_ori = self._rot_err_axisangle(R_tgt, R_cur)
        return e_pos, e_ori

    def _pack_state(self, qadr, vadr=None):
        """Read [q; qdot] (14 floats) for a single plant from mj_data."""
        q = self.mj_data.qpos[qadr].copy()
        # For hinges, qveladr == qposadr, but the shared scene also contains
        # a free-joint box whose qvel addresses are shifted by +1 for each
        # preceding freejoint. Use the explicit dofadr list when provided.
        v = self.mj_data.qvel[vadr if vadr is not None else qadr].copy()
        return np.concatenate([q, v]).astype(np.float64)

    @property
    def obs_dim(self) -> int:
        """
        Observation o(t) (task-space tracking formulation):
          2  (|ĥ_1|, |ĥ_2|)                   — SISO channel magnitudes
          + 2  (δ̂_1, δ̂_2)                      — semantic novelty
          + 2  (||Δxyz_1||, ||Δxyz_2||)         — EE position-error norms [m]
          + 2  (||Δθ_1||, ||Δθ_2||)             — EE orientation-error norms [rad]
          + 2·3  (Δxyz_{1,2})                   — EE position-error vectors
                                                 (end-effector xyz diff from
                                                 target, per plant)
          + 2·3  (Δθ_{1,2})                     — EE orientation-error axis-
                                                 angle vectors (magnitude =
                                                 angle in rad, direction =
                                                 rotation axis)
          + 2·Q  (ŝ_1, ŝ_2)                    — fused semantic features
          + 2  (p_{s,1}(t-1), p_{s,2}(t-1))     — previous success probs
          + 2  (ζ*_1(t-1), ζ*_2(t-1))           — previous stability thresholds
        Total = 24 + 2·Q  (= 792 for Q=384).
        """
        return 2 + 2 + 2 + 2 + 2 * 3 + 2 * 3 + 2 * cfg.Q + 2 + 2

    def reset(self) -> torch.Tensor:
        """Reset environment for a new episode. Returns initial observation."""
        self.t = 0

        # Soft-output controller gain (run-I): EMA of the policy's per-step Φ,
        # applied in place of the old torque zero-order-hold. Initialised to
        # zero (no control authority before the first policy gain arrives); the
        # torque is recomputed each step from the live error so it never freezes.
        self.Phi1_eff = None
        self.Phi2_eff = None

        # Reset plant states
        if self.use_mujoco and self.mj_data is not None:
            mujoco.mj_resetData(self.mj_model, self.mj_data)
            # mj_resetData leaves derived quantities (xpos/xmat/xquat) at
            # their allocation-time defaults (zero / identity). Call forward
            # once so the first _current_ee_pose() after reset reflects the
            # actual rest pose of the arm.
            mujoco.mj_forward(self.mj_model, self.mj_data)
            if self.u1_qadr is not None and self.u2_qadr is not None:
                self.x1 = self._pack_state(self.u1_qadr, self.u1_vadr)
                self.x2 = self._pack_state(self.u2_qadr, self.u2_vadr)
            else:
                # Fallback: single-arm scene or missing joint names.
                nv = min(cfg.DU, self.mj_model.nv)
                self.x1[:nv] = self.mj_data.qpos[:nv]
                self.x1[cfg.DU:cfg.DU + nv] = self.mj_data.qvel[:nv]
        else:
            self.x1 = np.random.randn(cfg.DX) * 0.1
            self.x2 = np.random.randn(cfg.DX) * 0.1

        # Per-plant target states  x*_i = [q*_i; 0].  U1 is a precision
        # insertion task (target: arm extended toward insertion fixture);
        # U2 is coarse pick-and-place (target: arm above workspace). The
        # target velocity is 0 (rest at the goal). Joint-space targets are
        # reasonable defaults for the 7-DOF Franka Panda; swap for the true
        # task-specific goals when a MuJoCo scene with insertion/pick
        # fixtures is wired in.
        self.x_target_1 = np.zeros(cfg.DX, dtype=np.float64)
        self.x_target_1[:cfg.DU] = np.array(
            [0.0, -0.400, 0.0, -2.000, 0.0, 1.600, 0.785]   # U1: insertion pose
        )
        self.x_target_2 = np.zeros(cfg.DX, dtype=np.float64)
        self.x_target_2[:cfg.DU] = np.array(
            [0.3, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]   # U2: pick-and-place
        )

        # Pre-compute task-space targets (EE position + orientation) by FK-ing
        # the joint-space target on a temporary MjData. Done once per episode
        # because x_target_{1,2} are constant within an episode.
        self.ee_tgt_xyz_1, self.ee_tgt_R_1 = self._compute_target_ee_pose(
            self.x_target_1, self.u1_qadr, self.u1_ee_bid,
        )
        self.ee_tgt_xyz_2, self.ee_tgt_R_2 = self._compute_target_ee_pose(
            self.x_target_2, self.u2_qadr, self.u2_ee_bid,
        )

        # ---- LQR baseline (once per episode) ----
        # Solve discrete-time LQR on the linearisation at reset → Φ_lqr_i.
        # The actor then learns a small diagonal-PD residual on top. This is
        # the "low-dim action + stable warm-start" recipe common in RL-on-
        # Franka work — drops the search space from 197 → 29 and gives the
        # actor a stabilising controller for free at episode start.
        if (self.use_mujoco and self.mj_data is not None
                and self.u1_qadr is not None and self.u2_qadr is not None
                and self.u1_vadr is not None and self.u2_vadr is not None
                and self.u1_actids is not None and self.u2_actids is not None):
            A1_t, B1_t = linearize_panda_plant(
                self.mj_model, self.mj_data,
                self.u1_qadr, self.u1_vadr, self.u1_actids,
            )
            A2_t, B2_t = linearize_panda_plant(
                self.mj_model, self.mj_data,
                self.u2_qadr, self.u2_vadr, self.u2_actids,
            )
        else:
            A1_t, B1_t = linearize(self.x1[:cfg.DU], self.x1[cfg.DU:], None, None)
            A2_t, B2_t = linearize(self.x2[:cfg.DU], self.x2[cfg.DU:], None, None)
        A1_np = A1_t.detach().cpu().numpy().astype(np.float64)
        B1_np = B1_t.detach().cpu().numpy().astype(np.float64)
        A2_np = A2_t.detach().cpu().numpy().astype(np.float64)
        B2_np = B2_t.detach().cpu().numpy().astype(np.float64)
        Phi_lqr_1_np = solve_dlqr_phi(A1_np, B1_np, cfg.Q1_COST, cfg.R1_COST)
        Phi_lqr_2_np = solve_dlqr_phi(A2_np, B2_np, cfg.Q2_COST, cfg.R2_COST)
        self.Phi_lqr_1 = torch.from_numpy(Phi_lqr_1_np).float().to(self.device)
        self.Phi_lqr_2 = torch.from_numpy(Phi_lqr_2_np).float().to(self.device)

        # Reset semantic pipeline
        self.s1_prev = None
        self.s2_prev = None
        self.s11_raw_prev = None
        self.s12_raw_prev = None
        self.s2_raw_prev = None
        self.tokens_1_prev = None
        self.tokens_2_prev = None
        self.s11_acc = None
        self.s12_acc = None
        self.s2_acc = None
        for ema in self.I_ema.values():
            ema.reset()
        self.s1_hat = torch.zeros(1, cfg.Q, device=self.device)
        self.s2_hat = torch.zeros(1, cfg.Q, device=self.device)
        self.delta_hat_1 = None
        self.delta_hat_2 = None
        self.p_s1_prev = 0.5
        self.p_s2_prev = 0.5
        self.zeta1_prev = 0.5
        self.zeta2_prev = 0.5

        for pid in [1, 2]:
            self.diff_tx[pid].reset([pid])

        return self._build_observation()

    def _build_observation(self) -> torch.Tensor:
        """
        Build RL observation vector.
        o(t) = (|ĥ_1|, |ĥ_2|, δ̂_i, ||e_trk_i||, ŝ_i, p_{s,i}(t-1), ζ*_i(t-1))

        The channel is SISO — one scalar ĥ_i ∈ ℂ per plant (no antenna axis).
        The tracking error ||e_trk_i|| is the **physical-state** error
        ||x_i(t) − x*_i||, i.e. the stacked joint-angle + joint-velocity
        distance from the plant's target (position/angle diff), matching the
        quadratic control cost J_i in (eq 44).
        """
        # SISO channel realisation for this observation.
        h1, h2 = sample_channel_pair(batch=1, device=self.device)
        h1_mag = channel_gain(h1).sqrt().item()
        h2_mag = channel_gain(h2).sqrt().item()

        # Novelty (delta_hat)
        if self.s1_prev is not None:
            delta1 = torch.norm(self.s1_hat - self.s1_prev) / (torch.norm(self.s1_hat) + 1e-8)
            delta2 = torch.norm(self.s2_hat - self.s2_prev) / (torch.norm(self.s2_hat) + 1e-8)
        else:
            delta1 = torch.tensor(1.0)
            delta2 = torch.tensor(1.0)

        # Task-space tracking errors (end-effector cartesian position + axis-
        # angle orientation vs. FK(x_target)). Both the scalar norms (4 total:
        # 2 pos + 2 ori) and the full 3-d vectors (12 total: 6 per plant) go
        # into the observation so the policy has both summary and direction.
        e_ee_pos_1, e_ee_ori_1 = self.get_ee_errors(1)
        e_ee_pos_2, e_ee_ori_2 = self.get_ee_errors(2)

        obs = torch.tensor([
            h1_mag, h2_mag,
            delta1.item(), delta2.item(),
            float(np.linalg.norm(e_ee_pos_1)),
            float(np.linalg.norm(e_ee_pos_2)),
            float(np.linalg.norm(e_ee_ori_1)),
            float(np.linalg.norm(e_ee_ori_2)),
        ], device=self.device, dtype=torch.float32)

        e_ee_pos_1_t = torch.from_numpy(e_ee_pos_1).float().to(self.device)
        e_ee_pos_2_t = torch.from_numpy(e_ee_pos_2).float().to(self.device)
        e_ee_ori_1_t = torch.from_numpy(e_ee_ori_1).float().to(self.device)
        e_ee_ori_2_t = torch.from_numpy(e_ee_ori_2).float().to(self.device)

        obs = torch.cat([
            obs,
            e_ee_pos_1_t, e_ee_ori_1_t,
            e_ee_pos_2_t, e_ee_ori_2_t,
            self.s1_hat.squeeze(0),
            self.s2_hat.squeeze(0),
            torch.tensor([self.p_s1_prev, self.p_s2_prev,
                          self.zeta1_prev, self.zeta2_prev],
                         device=self.device, dtype=torch.float32),
        ])

        return obs.unsqueeze(0)  # (1, obs_dim)

    def _render_and_encode(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Produce (s1, tokens1, s2, tokens2) for the current simulator state.

        `s_i` is the spatial-mean-pooled (1, Q) feature that feeds the codec
        and the RL observation (unchanged transport path). `tokens_i` is the
        (1, Hf, Wf, Q) pre-pool token grid consumed *only* by the 2D entropy
        estimator in `compute_I_per_slot` — keeping it separate preserves the
        existing transmission pipeline.

        Real-Theia path: render MuJoCo at two camera ids, normalise for
        ImageNet, run Theia once per camera and split the output into
        (pooled feature, token grid).

        Placeholder path: synthesise a self-consistent (s, tokens) pair so
        downstream calls don't special-case.
        """
        if not (self.use_real_theia and self.mj_renderer is not None):
            s1, t1 = self.theia.encode_random_with_tokens(1, self.device)
            s2, t2 = self.theia.encode_random_with_tokens(1, self.device)
            return s1, t1, s2, t2

        def _encode(cam_id):
            self.mj_renderer.update_scene(self.mj_data, camera=cam_id)
            img = self.mj_renderer.render()                 # (224, 224, 3) uint8
            x = torch.from_numpy(img).unsqueeze(0).to(self.device)   # (1, H, W, 3)
            x = preprocess_rgb(x)
            return self.theia.forward_with_tokens(x)        # (1, Q), (1, Hf, Wf, Q)

        s1, t1 = _encode(self.cam_id_1)
        if self.cam_id_2 != self.cam_id_1:
            s2, t2 = _encode(self.cam_id_2)
        else:
            s2, t2 = s1.clone(), t1.clone()
        return s1, t1, s2, t2

    def step(
        self,
        alpha: torch.Tensor,
        Kp1: torch.Tensor,
        Kd1: torch.Tensor,
        Kp2: torch.Tensor,
        Kd2: torch.Tensor,
        lambda_vec: np.ndarray,
    ) -> Tuple[torch.Tensor, float, bool, Dict]:
        """
        Execute one time slot.

        Args:
            alpha:           (1,1) or scalar -- RSMA power split
            Kp1, Kd1:        (1, Du) -- diagonal PD residual for plant 1
            Kp2, Kd2:        (1, Du) -- diagonal PD residual for plant 2
            lambda_vec:      (2,) -- current Lagrangian multipliers

        The control gain applied is
            Φ_apply_i = Φ_lqr_i  +  DELTA_SCALE · [diag(Kp_i) | diag(Kd_i)]
        Φ_lqr_i is the per-episode LQR baseline solved in env.reset();
        the actor learns only the 14-dim residual (Kp, Kd) per plant.

        Returns:
            next_obs: (1, obs_dim)
            reward: float
            done: bool
            info: dict with metrics
        """
        self.t += 1

        # Ensure tensors
        if alpha.dim() == 0:
            alpha = alpha.unsqueeze(0).unsqueeze(0)
        alpha_val = alpha.squeeze()

        # ---- 1. Generate semantic features ----
        # `s_i` feeds the codec/RL path (flat, Q-dim); `tokens_i` feeds the
        # 2D-entropy estimator in compute_I_per_slot only.
        s1, tokens_1, s2, tokens_2 = self._render_and_encode()

        # ---- 2. Compute analytical quantities ----
        p_s1, p_s2 = success_probabilities(alpha_val)

        # Linearize dynamics at the current (q, qdot, u=0) operating point.
        # Path (a): real MuJoCo with resolved per-plant joint / actuator
        #           addresses -> mjd_transitionFD on the shared sim and
        #           slice out each plant's 14x14 / 14x7 block.
        # Path (b): placeholder (no sim, no addresses) -> double-integrator
        #           toy dynamics of the correct shape for shape-only tests.
        q1    = self.x1[:cfg.DU]
        qdot1 = self.x1[cfg.DU:]
        q2    = self.x2[:cfg.DU]
        qdot2 = self.x2[cfg.DU:]
        if (self.use_mujoco and self.mj_data is not None
                and self.u1_qadr is not None and self.u2_qadr is not None
                and self.u1_vadr is not None and self.u2_vadr is not None
                and self.u1_actids is not None and self.u2_actids is not None):
            A1_t, B1_t = linearize_panda_plant(
                self.mj_model, self.mj_data,
                self.u1_qadr, self.u1_vadr, self.u1_actids,
            )
            A2_t, B2_t = linearize_panda_plant(
                self.mj_model, self.mj_data,
                self.u2_qadr, self.u2_vadr, self.u2_actids,
            )
        else:
            A1_t, B1_t = linearize(q1, qdot1, None, None)
            A2_t, B2_t = linearize(q2, qdot2, None, None)
        A1_t = A1_t.to(self.device); B1_t = B1_t.to(self.device)
        A2_t = A2_t.to(self.device); B2_t = B2_t.to(self.device)

        # ---- Build Φ_apply from LQR baseline + diagonal-PD residual ----
        # Kp_i, Kd_i are 1×Du tanh-bounded per-joint gains from the actor.
        # Compose into the residual Φ_delta = [diag(Kp) | diag(Kd)] ∈ ℝ^(Du×Dx),
        # scaled by DELTA_SCALE, added to the per-episode LQR baseline.
        def _diag_phi(Kp_t: torch.Tensor, Kd_t: torch.Tensor) -> torch.Tensor:
            kp = Kp_t.detach().reshape(-1)
            kd = Kd_t.detach().reshape(-1)
            top = torch.diag(kp)                    # (Du, Du) — position rows
            bot = torch.diag(kd)                    # (Du, Du) — velocity rows
            return torch.cat([top, bot], dim=1)     # (Du, 2·Du) == (Du, Dx)

        delta1 = cfg.DELTA_SCALE * _diag_phi(Kp1, Kd1)
        delta2 = cfg.DELTA_SCALE * _diag_phi(Kp2, Kd2)
        # Move LQR baseline to delta's device if necessary (one-off no-op
        # after first step). Then Φ_apply = Φ_lqr + δ.
        Phi1_new = (self.Phi_lqr_1.to(delta1.device) + delta1)
        Phi2_new = (self.Phi_lqr_2.to(delta2.device) + delta2)

        # Soft output (run-I) kept as a no-op pass-through with PHI_EMA_BETA=1.
        # β<1 would EMA-smooth the residual; β=1 means Φ_apply = Φ_lqr + δ
        # directly each step. Detached so no autograd graph crosses steps.
        beta = cfg.PHI_EMA_BETA
        if self.Phi1_eff is None:
            self.Phi1_eff = Phi1_new.clone()
            self.Phi2_eff = Phi2_new.clone()
        else:
            self.Phi1_eff = beta * Phi1_new + (1.0 - beta) * self.Phi1_eff
            self.Phi2_eff = beta * Phi2_new + (1.0 - beta) * self.Phi2_eff

        # Stability thresholds  (eq 38) — evaluated on the applied (EMA) gain.
        zeta1 = stability_threshold(A1_t, B1_t, self.Phi1_eff, self.P_lyap, rho=cfg.RHO_1)
        zeta2 = stability_threshold(A2_t, B2_t, self.Phi2_eff, self.P_lyap, rho=cfg.RHO_2)

        # ---- 3. Channel simulation ----
        h1_hat, h2_hat = sample_channel_pair(1, self.device)
        X = channel_gain(h1_hat).squeeze()
        Y = channel_gain(h2_hat).squeeze()

        gamma_11 = sinr_phase1(alpha_val, X, Y)
        gamma_2 = sinr_phase2(alpha_val, X, Y)
        gamma_12 = sinr_phase3(alpha_val, X, Y)

        # Decoding success (Bernoulli sampling based on joint p_s)
        success_1 = (torch.rand(1, device=self.device) < p_s1.detach()).item()
        success_2 = (torch.rand(1, device=self.device) < p_s2.detach()).item()

        # Semantic similarity for soft fusion. U1's reconstruction is bounded
        # by its *weaker* sub-stream (s_{1,2}, decoded last in SIC → lowest
        # SINR), so we use stream="12". U2 uses its own curve "2".
        eps_1 = epsilon_gamma(gamma_12, stream="12").detach().item() if success_1 else 0.0
        eps_2 = epsilon_gamma(gamma_2,  stream="2").detach().item()  if success_2 else 0.0

        # ---- 4. Split, decide tx mode, compute per-sub-stream I ----
        # Split s1 via frozen mask: top_idx = high-importance dims (s11),
        # bot_idx = low-importance dims (s12). Plant 2 is un-split (s2).
        s11 = s1[:, self.top_idx]  # (1, Q1)
        s12 = s1[:, self.bot_idx]  # (1, Q2)

        d1 = self.diff_tx[1].decide_mode(1, eps_1)  # 1=ref, 0=diff
        d2 = self.diff_tx[2].decide_mode(2, eps_2)

        # tx (what the codec ships): s in ref mode, Δs in diff mode.
        def _tx_and_mode(curr, prev, d):
            if d == 1 or prev is None:
                return curr, "ref"
            return curr - prev, "diff"

        tx_11, m_11 = _tx_and_mode(s11, self.s11_raw_prev, d1)
        tx_12, m_12 = _tx_and_mode(s12, self.s12_raw_prev, d1)
        tx_2,  m_2  = _tx_and_mode(s2,  self.s2_raw_prev,  d2)

        # I is the 2D entropy (eq 12) of the actually-transmitted token grid:
        # ref mode feeds tokens_k(t), diff mode feeds Δtokens. Per-channel 2D
        # entropy is averaged over the sub-stream's channel subset (top_idx
        # for s11, bot_idx for s12, full Q for s2); six EMA smoothers keep
        # ref and diff distributions from mixing.
        def _tokens_for_entropy(tokens_curr, tokens_prev, d, idx=None):
            t = tokens_curr if idx is None else tokens_curr[..., idx]
            if d == 1 or tokens_prev is None:
                return t
            t_prev = tokens_prev if idx is None else tokens_prev[..., idx]
            return t - t_prev

        tokens_11 = _tokens_for_entropy(tokens_1, self.tokens_1_prev, d1, self.top_idx)
        tokens_12 = _tokens_for_entropy(tokens_1, self.tokens_1_prev, d1, self.bot_idx)
        tokens_s2 = _tokens_for_entropy(tokens_2, self.tokens_2_prev, d2)

        I11_t = self.I_ema[("s11", m_11)].update(
            compute_I_per_slot(tokens_11, name=f"s11_{m_11}"))
        I12_t = self.I_ema[("s12", m_12)].update(
            compute_I_per_slot(tokens_12, name=f"s12_{m_12}"))
        I2_t  = self.I_ema[("s2",  m_2)].update(
            compute_I_per_slot(tokens_s2, name=f"s2_{m_2}"))

        # Cache sender-side raw previous for next slot's Δs / Δtokens.
        self.s11_raw_prev = s11.detach().clone()
        self.s12_raw_prev = s12.detach().clone()
        self.s2_raw_prev  = s2.detach().clone()
        self.tokens_1_prev = tokens_1.detach().clone()
        self.tokens_2_prev = tokens_2.detach().clone()

        # ---- 5. Encode, channel, decode ----
        # Channel carries tx_k (= s or Δs depending on d); receiver reconstructs
        # by overwriting (ref mode) or accumulating onto s{11,12,2}_acc (diff).
        # Per Eq (16) single-ε-per-substream assumption we use the ref-trained
        # codec for both modes (diff is handled by the accumulator below).
        s_bar_11 = self.codec.enc("11", "ref")(tx_11)
        s_bar_12 = self.codec.enc("12", "ref")(tx_12)
        s_bar_2  = self.codec.enc("2",  "ref")(tx_2)

        def add_noise(s_bar, sinr_val):
            noise_std = 1.0 / (torch.sqrt(sinr_val.detach().clamp(min=0.01)) + 1e-8)
            return s_bar + noise_std * torch.randn_like(s_bar)

        s_bar_11_rx = add_noise(s_bar_11, gamma_11) if success_1 else torch.zeros_like(s_bar_11)
        s_bar_12_rx = add_noise(s_bar_12, gamma_12) if success_1 else torch.zeros_like(s_bar_12)
        s_bar_2_rx = add_noise(s_bar_2, gamma_2) if success_2 else torch.zeros_like(s_bar_2)

        # Decode back to the tx-domain (s or Δs depending on m_{11,12,2}).
        tx_11_dec = self.codec.dec("11", "ref")(s_bar_11_rx)
        tx_12_dec = self.codec.dec("12", "ref")(s_bar_12_rx)
        tx_2_dec  = self.codec.dec("2",  "ref")(s_bar_2_rx)

        # Lift tx-domain decode back into s-domain via per-sub-stream accumulator.
        def _reconstruct(tx_dec, mode, acc, success):
            if mode == "ref" or acc is None:
                s_dec = tx_dec
            else:
                s_dec = acc + tx_dec                    # Δs accumulation
            new_acc = s_dec.detach().clone() if success else acc
            return s_dec, new_acc

        s11_dec, self.s11_acc = _reconstruct(tx_11_dec, m_11, self.s11_acc, success_1)
        s12_dec, self.s12_acc = _reconstruct(tx_12_dec, m_12, self.s12_acc, success_1)
        s2_dec,  self.s2_acc  = _reconstruct(tx_2_dec,  m_2,  self.s2_acc,  success_2)

        # Reassemble full s1 from decoded sub-streams.
        s1_dec = torch.zeros(1, cfg.Q, device=self.device)
        s1_dec[:, self.top_idx] = s11_dec
        s1_dec[:, self.bot_idx] = s12_dec

        # Prediction  (eq 24)
        if self.s1_hat is not None and self.delta_hat_1 is not None:
            s1_pred = predict_semantic(self.s1_hat, self.delta_hat_1)
        else:
            s1_pred = s1_dec

        if self.s2_hat is not None and self.delta_hat_2 is not None:
            s2_pred = predict_semantic(self.s2_hat, self.delta_hat_2)
        else:
            s2_pred = s2_dec

        # Soft fusion  (eq 25)
        s1_hat_new = eps_1 * s1_dec + (1.0 - eps_1) * s1_pred
        s2_hat_new = eps_2 * s2_dec + (1.0 - eps_2) * s2_pred

        # Update residuals for next prediction
        self.delta_hat_1 = (s1_hat_new - self.s1_hat).detach() if self.s1_hat is not None else None
        self.delta_hat_2 = (s2_hat_new - self.s2_hat).detach() if self.s2_hat is not None else None

        self.s1_prev = self.s1_hat.detach().clone() if self.s1_hat is not None else None
        self.s2_prev = self.s2_hat.detach().clone() if self.s2_hat is not None else None
        self.s1_hat = s1_hat_new.detach()
        self.s2_hat = s2_hat_new.detach()

        # ---- 6. Apply control (joint-torque tracker + gravity feed-forward) ----
        # Actuators are TORQUE motors now (ctrl = joint torque), so the applied
        # input matches the torque-input model A,B (=> ζ, J) from
        # linearize_panda_plant (B = ∂state/∂ctrl). Control law (Section III-C,
        # promoted from regulator to TRACKER):
        #     τ_i = qfrc_bias_i (gravity + Coriolis comp)  +  Φ_i · e_pre_i
        # e_pre_i = x_i − x*_i is the PRE-step tracking error, so the feedback
        # drives x → x* (not x → 0). The gravity feed-forward lets the arm hold
        # a nonzero target; only the feedback term Φ·e enters the LQR cost J.
        # u is a .detach()ed numpy copy, so the U_CLIP clip is env/reward-side
        # only and never touches the actor gradient.
        e_pre_1 = self.x1 - self.x_target_1
        e_pre_2 = self.x2 - self.x_target_2
        e1_t = torch.from_numpy(e_pre_1).float().to(self.device)
        e2_t = torch.from_numpy(e_pre_2).float().to(self.device)
        # Soft-output control (run-I): torque is the EMA-smoothed gain Φ_eff
        # applied to the LIVE pre-step error. Recomputed every step, so it tracks
        # the moving state and never freezes — replacing the old torque ZOH that
        # re-applied a stale, state-mismatched command on every dropout and kept
        # the arm from settling. u1/u2 are the ACTUALLY-applied torques and feed
        # the LQR cost J.
        u1 = np.clip((self.Phi1_eff @ e1_t).detach().cpu().numpy(),
                     -cfg.TORQUE_LIMITS, cfg.TORQUE_LIMITS)
        u2 = np.clip((self.Phi2_eff @ e2_t).detach().cpu().numpy(),
                     -cfg.TORQUE_LIMITS, cfg.TORQUE_LIMITS)

        # Step MuJoCo or simulate
        if self.use_mujoco and self.mj_data is not None:
            # qfrc_bias (gravity + Coriolis) is current here: linearize_panda_plant
            # snapshots/restores state and ends with mj_forward, and nothing has
            # stepped the sim since. Per-plant DOF rows are sliced by vadr.
            bias = self.mj_data.qfrc_bias
            if self.u1_actids is not None:
                self.mj_data.ctrl[self.u1_actids] = bias[self.u1_vadr] + u1[:7]
            if self.u2_actids is not None:
                self.mj_data.ctrl[self.u2_actids] = bias[self.u2_vadr] + u2[:7]
            mujoco.mj_step(self.mj_model, self.mj_data)
            # Read per-plant state vectors back from the shared sim.
            if self.u1_qadr is not None and self.u2_qadr is not None:
                self.x1 = self._pack_state(self.u1_qadr, self.u1_vadr)
                self.x2 = self._pack_state(self.u2_qadr, self.u2_vadr)
        else:
            # Simple Euler with placeholder dynamics
            A1_np = A1_t.detach().cpu().numpy()
            B1_np = B1_t.detach().cpu().numpy()
            A2_np = A2_t.detach().cpu().numpy()
            B2_np = B2_t.detach().cpu().numpy()

            noise1 = np.random.randn(cfg.DX) * 0.001
            noise2 = np.random.randn(cfg.DX) * 0.001

            if success_1:
                self.x1 = A1_np @ self.x1 + B1_np @ u1 + noise1
            else:
                self.x1 = A1_np @ self.x1 + noise1

            if success_2:
                self.x2 = A2_np @ self.x2 + B2_np @ u2 + noise2
            else:
                self.x2 = A2_np @ self.x2 + noise2

        # ---- 7. Compute reward  (eq 48) ----
        # Semantic rates -- per-slot I_k(t) replaces the phi_i(k) * I_k product
        R11 = semantic_rate(gamma_11, I11_t, stream="11")
        R12 = semantic_rate(gamma_12, I12_t, stream="12")
        R2  = semantic_rate(gamma_2,  I2_t,  stream="2")
        R_total = (R11 + R12 + R2).item()                                # bits/s

        # Control cost  (paper eq 44):
        #   J_i = e_trk_i^T Q_i e_trk_i + u_i^T R_i u_i
        # where e_trk_i = x_i(t) − x*_i is the per-plant physical-state
        # tracking error (joint-angle + joint-velocity diff). U1 and U2 have
        # distinct task targets, hence per-plant x_target_*.
        e_trk_1 = self.x1 - self.x_target_1
        e_trk_2 = self.x2 - self.x_target_2
        J1 = float(e_trk_1 @ cfg.Q1_COST @ e_trk_1 + u1 @ cfg.R1_COST @ u1)
        J2 = float(e_trk_2 @ cfg.Q2_COST @ e_trk_2 + u2 @ cfg.R2_COST @ u2)

        # Stability violations  (eq 50)
        c1 = max(0.0, zeta1.item() - p_s1.item())
        c2 = max(0.0, zeta2.item() - p_s2.item())

        # Task-space tracking error (read once, reused below in info{}).
        # Cartesian Δxyz [m] and axis-angle Δθ [rad] for both plants.
        e_ee_pos_1_vec, e_ee_ori_1_vec = self.get_ee_errors(1)
        e_ee_pos_2_vec, e_ee_ori_2_vec = self.get_ee_errors(2)
        e_ee_pos_1 = float(np.linalg.norm(e_ee_pos_1_vec))
        e_ee_ori_1 = float(np.linalg.norm(e_ee_ori_1_vec))
        e_ee_pos_2 = float(np.linalg.norm(e_ee_pos_2_vec))
        e_ee_ori_2 = float(np.linalg.norm(e_ee_ori_2_vec))

        # Reward shape — selectable via cfg.REWARD_STYLE.
        #
        # "drqv2": bounded dense reward, suited to DDPG-style critic
        #          learning (drqv2 default). Per-step ∈ ~[-0.15, 1.5];
        #          ep_reward over 200 steps therefore ∈ ~[-30, 300].
        #          Components:
        #            r_track_i = exp(-(‖Δxyz_i‖/σ_p)²)
        #                      · exp(-(‖Δθ_i‖/σ_o_i)²)         ∈ [0,1]
        #              (U2 is reach-only — σ_o_2 set huge in cfg so the
        #               orientation factor is identically 1 there.)
        #            r_comm    = clip(R_normalised, 0, 1)
        #            r_ctrl    = -k_u · Σ(u_j / τ_max_j)²
        #            reward    = 0.5·(r_track_1 + r_track_2)
        #                      + R_COMM_WEIGHT · r_comm
        #                      + r_ctrl
        #          Stability constraint (c_i = [ζ* - p_s]+) is not in the
        #          reward — focus is converge-first under RSMA. lambda_vec
        #          is ignored in this branch.
        #
        # "paper": legacy DSAC-T reward (R − ω·J − λ·c − task_term) scaled
        #          by REWARD_SCALE. Kept for A/B against the new agent.
        R_normalised = R_total / cfg.B_HZ              # bits/s/Hz, also used by "drqv2" r_comm
        J_normalised = float((J1 + J2) / cfg.J_SCALE)  # diagnostic only

        if cfg.REWARD_STYLE == "drqv2":
            r_track_1 = (math.exp(-(e_ee_pos_1 / cfg.R_TRACK_POS_SIGMA) ** 2)
                         * math.exp(-(e_ee_ori_1 / cfg.R_TRACK_ORI_SIGMA_1) ** 2))
            r_track_2 = (math.exp(-(e_ee_pos_2 / cfg.R_TRACK_POS_SIGMA) ** 2)
                         * math.exp(-(e_ee_ori_2 / cfg.R_TRACK_ORI_SIGMA_2) ** 2))
            r_comm = float(min(max(R_normalised, 0.0), 1.0))
            u_norm_sq = float(
                np.sum((u1 / cfg.TORQUE_LIMITS) ** 2)
                + np.sum((u2 / cfg.TORQUE_LIMITS) ** 2)
            )
            r_ctrl = -cfg.R_CTRL_WEIGHT * u_norm_sq
            # Stability constraint penalty (fixed-weight, NOT Lagrangian).
            # c_i = max(0, ζ*_i − p_s,i) — gives α a real reward gradient
            # (previously locked at 0.736 because r_comm was too small to
            # matter) and pressures Φ toward lower ζ. See cfg.LAMBDA_C_PENALTY
            # comment for the derivation of the 0.1 default weight.
            r_constraint = -cfg.LAMBDA_C_PENALTY * (c1 + c2)
            reward = (0.5 * (r_track_1 + r_track_2)
                      + cfg.R_COMM_WEIGHT * r_comm
                      + r_ctrl
                      + r_constraint)
            R_in_reward = cfg.R_COMM_WEIGHT * r_comm
        elif cfg.REWARD_STYLE == "sparse":
            # 0/-1 goal-conditioned reward — both EE within SPARSE_POS_TOL of
            # their target xyz ⇒ 0, else -1. Orientation is NOT in the goal
            # (matching FetchReach). Only learnable via HER replay: at sample
            # time the buffer relabels desired = achieved-from-future, which
            # turns failed (-1) trajectories into successful (0) ones under
            # the relabeled goal.
            reward = (0.0
                      if (e_ee_pos_1 < cfg.SPARSE_POS_TOL
                          and e_ee_pos_2 < cfg.SPARSE_POS_TOL)
                      else -1.0)
            R_in_reward = 0.0
        else:
            # Legacy paper-eq-48 branch (kept for fallback / A/B).
            R_in_reward_unscaled = cfg.R_WEIGHT * R_total
            task_term = (cfg.W_TASK_POS * (e_ee_pos_1 + e_ee_pos_2)
                         + cfg.W_TASK_ORI_1 * e_ee_ori_1
                         + cfg.W_TASK_ORI_2 * e_ee_ori_2)
            reward = (R_in_reward_unscaled
                      - cfg.OMEGA_WEIGHT * (J1 + J2)
                      - lambda_vec[0] * c1
                      - lambda_vec[1] * c2
                      - task_term)
            reward = reward / cfg.REWARD_SCALE
            R_in_reward = R_in_reward_unscaled / cfg.REWARD_SCALE

        # Cache
        self.p_s1_prev = p_s1.item()
        self.p_s2_prev = p_s2.item()
        self.zeta1_prev = zeta1.item()
        self.zeta2_prev = zeta2.item()

        # Done condition
        done = (self.t >= cfg.EPISODE_LENGTH)

        # Build next observation
        next_obs = self._build_observation()

        # ---- Tracking errors for diagnostic logging ----
        # Joint-space (kept for continuity / J-cost interpretation):
        #   e_pos_i = ||q_i - q_i*||,  e_vel_i = ||qdot_i - qdot_i*||
        # Task-space (new; physically interpretable "did the arm arrive?"):
        #   e_ee_pos_i = ||Δxyz_i||  [m],  e_ee_ori_i = ||Δθ_i||  [rad]
        e_pos_1 = float(np.linalg.norm(e_trk_1[:cfg.DU]))
        e_vel_1 = float(np.linalg.norm(e_trk_1[cfg.DU:]))
        e_pos_2 = float(np.linalg.norm(e_trk_2[:cfg.DU]))
        e_vel_2 = float(np.linalg.norm(e_trk_2[cfg.DU:]))
        # e_ee_pos_{1,2} / e_ee_ori_{1,2} already computed above for the
        # task-completion reward term; reused here for diagnostic logging.

        # Task-completion flags: EE pose within tol AND essentially stopped.
        # Per-plant ORI tolerance — U2's is inf so the ori check is bypassed.
        task_done_1 = bool(
            (e_ee_pos_1 < cfg.TASK_POS_TOL)
            and (e_ee_ori_1 < cfg.TASK_ORI_TOL_1)
            and (e_vel_1     < cfg.TASK_VEL_TOL))
        task_done_2 = bool(
            (e_ee_pos_2 < cfg.TASK_POS_TOL)
            and (e_ee_ori_2 < cfg.TASK_ORI_TOL_2)
            and (e_vel_2     < cfg.TASK_VEL_TOL))

        # Diagnostic norms. Under the LQR-baseline + PD-residual scheme,
        # report:
        #   Phi*_norm     : ‖Φ_apply‖ = ‖Φ_lqr + δ‖ — the gain actually used
        #   Phi*_eff_norm : ‖Φ_eff‖ (same as Phi*_norm when PHI_EMA_BETA=1)
        # The residual ‖δ‖ alone tells whether the actor is contributing or
        # the LQR baseline carries everything; logged as Phi*_delta_norm.
        Phi1_norm        = float(torch.linalg.norm(Phi1_new).item())
        Phi2_norm        = float(torch.linalg.norm(Phi2_new).item())
        Phi1_eff_norm    = float(torch.linalg.norm(self.Phi1_eff).item())
        Phi2_eff_norm    = float(torch.linalg.norm(self.Phi2_eff).item())
        Phi1_lqr_norm    = float(torch.linalg.norm(self.Phi_lqr_1).item())
        Phi2_lqr_norm    = float(torch.linalg.norm(self.Phi_lqr_2).item())
        Phi1_delta_norm  = float(torch.linalg.norm(delta1).item())
        Phi2_delta_norm  = float(torch.linalg.norm(delta2).item())
        u1_norm          = float(np.linalg.norm(u1))
        u2_norm          = float(np.linalg.norm(u2))

        info = {
            "R_total": R_total,
            # R_normalised = physical spectral efficiency (bits/s/Hz), kept
            # for diagnostics / plotting. R_in_reward = R term as it enters
            # the reward (R_WEIGHT-multiplied, REWARD_SCALE-divided); used
            # by train.py to split r_B = reward − R_in_reward and by
            # agent._analytical_reward to add it back at actor-loss time.
            "R_normalised": R_normalised,
            "R_in_reward": R_in_reward,
            "J1": J1,
            "J2": J2,
            "J_normalised": J_normalised,
            "c1": c1,
            "c2": c2,
            "p_s1": p_s1.item(),
            "p_s2": p_s2.item(),
            "zeta1": zeta1.item(),
            "zeta2": zeta2.item(),
            "alpha": alpha_val.item(),
            "success_1": success_1,
            "success_2": success_2,
            "e_pos_1": e_pos_1,
            "e_vel_1": e_vel_1,
            "e_pos_2": e_pos_2,
            "e_vel_2": e_vel_2,
            "e_ee_pos_1": e_ee_pos_1,
            "e_ee_ori_1": e_ee_ori_1,
            "e_ee_pos_2": e_ee_pos_2,
            "e_ee_ori_2": e_ee_ori_2,
            "task_done_1": task_done_1,
            "task_done_2": task_done_2,
            # Actor / controller diagnostics (see norms computed above).
            "Phi1_norm":        Phi1_norm,
            "Phi2_norm":        Phi2_norm,
            "Phi1_eff_norm":    Phi1_eff_norm,
            "Phi2_eff_norm":    Phi2_eff_norm,
            "Phi1_lqr_norm":    Phi1_lqr_norm,
            "Phi2_lqr_norm":    Phi2_lqr_norm,
            "Phi1_delta_norm":  Phi1_delta_norm,
            "Phi2_delta_norm":  Phi2_delta_norm,
            "u1_norm":          u1_norm,
            "u2_norm":          u2_norm,
            # Hybrid-gradient extras: per-transition state needed to
            # recompute the analytical A(alpha) = R_normalised(alpha) at
            # actor-update time. Channel gains X=|hat_h1|^2, Y=|hat_h2|^2
            # are frozen realisations; I_k are the EMA-smoothed per-slot
            # entropies in bits.
            "X": float(X.item()),
            "Y": float(Y.item()),
            "I_11": float(I11_t.item()),
            "I_12": float(I12_t.item()),
            "I_2":  float(I2_t.item()),
            # HER-relevant fields: achieved EE xyz (after this step's dynamics)
            # and the per-episode desired EE xyz. Used by HERReplayBuffer to
            # relabel goals at sample time. axis-angle orientation is NOT in
            # the goal (position-only HER, matching FetchReach convention).
            "achieved_pos_1": (e_ee_pos_1_vec + self.ee_tgt_xyz_1).astype(np.float64),
            "achieved_pos_2": (e_ee_pos_2_vec + self.ee_tgt_xyz_2).astype(np.float64),
            "desired_pos_1":  self.ee_tgt_xyz_1.astype(np.float64),
            "desired_pos_2":  self.ee_tgt_xyz_2.astype(np.float64),
        }

        return next_obs, reward, done, info
