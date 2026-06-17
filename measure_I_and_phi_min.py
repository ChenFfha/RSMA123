"""
measure_I_and_phi_min.py

Data-driven computation of the paper-defined semantic constants on real
FetchReach Stage-1 data (Theia ViT-Small features):

  I_i      = H(FM)  -- 2D entropy of the patch-level feature map      (eq 13)
             FM in R^{H_f x W_f} is obtained from Theia's ViT backbone
             before spatial pooling (channel dim collapsed via L2 norm
             of the per-patch embedding, then percentile-binned).

  phi_min  = H(Delta FM | delta_i < delta_5%) / I_i                    (eq 12)
             Ratio of static-frame residual 2D entropy to the baseline.

  delta_0  = 75th percentile of the empirical delta_i distribution.

All three are then written into config.py in the semantic block.
"""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import warnings
warnings.filterwarnings("ignore")

import argparse
import numpy as np
import torch

from pretrain_splitter import _patch_transformers_for_theia


# ============================================================
# FetchReach trajectory collection (inlined from old fit_epsilon.py)
# ============================================================
def collect_trajectories(n_episodes=30, max_steps=50, image_size=224):
    """Collect images grouped by episode so that s_i(t) - s_i(t-1) is well
    defined on a single trajectory."""
    import gymnasium as gym
    import gymnasium_robotics
    from PIL import Image
    gymnasium_robotics.register_robotics_envs()

    env = gym.make("FetchReach-v4", render_mode="rgb_array")
    trajectories = []
    n_imgs = 0
    for ep in range(n_episodes):
        obs, _ = env.reset()
        imgs = []
        for _ in range(max_steps):
            goal = obs["desired_goal"]
            achieved = obs["achieved_goal"]
            action = np.zeros(4)
            action[:3] = np.clip((goal - achieved) * 5.0, -1, 1)

            img = env.render()
            img_pil = Image.fromarray(img).resize((image_size, image_size))
            imgs.append(np.array(img_pil, dtype=np.uint8))

            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        if len(imgs) >= 2:                           # need >=2 frames for residual
            trajectories.append(np.stack(imgs))
            n_imgs += len(imgs)
        if (ep + 1) % 10 == 0:
            print(f"  Collected {ep + 1}/{n_episodes} episodes "
                  f"({n_imgs} frames, {len(trajectories)} trajectories)")
    env.close()
    return trajectories


# ============================================================
# 1. Extract patch-level feature maps (keep spatial dim)
# ============================================================
def extract_theia_fm_per_traj(
    trajectories,
    device: str = "cpu",
    model_id: str = "theaiinstitute/theia-small-patch16-224-cdiv",
    batch_size: int = 32,
):
    """Return patch-level feature maps per trajectory.

    For each frame, we compute the L2 norm across the 384 channels of each
    of the H_f x W_f = 14 x 14 patch embeddings, yielding a scalar 2D map
    FM in R^{14 x 14}. This matches the paper's Fig. 13: each cell holds a
    scalar 'activation value m'.
    """
    _patch_transformers_for_theia()
    from transformers import AutoModel
    model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
    model = model.to(device).eval()

    fm_per_traj = []
    with torch.no_grad():
        for traj in trajectories:
            fm_chunks = []
            for i in range(0, len(traj), batch_size):
                batch = torch.from_numpy(traj[i:i + batch_size]).to(device)
                f = model.forward_feature(batch)          # (B, T, D)
                # Drop CLS if present: Theia outputs T = H*W patches (no CLS)
                B, T, D = f.shape
                side = int(np.sqrt(T))
                assert side * side == T, (
                    f"non-square patch grid: T={T}, expected square.")
                fm = torch.norm(f, dim=-1)                # (B, T) L2 over D
                fm = fm.reshape(B, side, side).cpu()      # (B, 14, 14)
                fm_chunks.append(fm)
            fm_per_traj.append(torch.cat(fm_chunks, dim=0))
    Hf, Wf = fm_per_traj[0].shape[-2:]
    print(f"  FM shape: H_f x W_f = {Hf} x {Wf}; "
          f"{len(fm_per_traj)} trajectories, "
          f"{sum(f.shape[0] for f in fm_per_traj)} frames")
    return fm_per_traj


# ============================================================
# 2. 2D entropy H(FM)
# ============================================================
def _neighborhood_mean(fm: np.ndarray) -> np.ndarray:
    """8-neighborhood mean at every interior position.
    fm: (H, W)  ->  n: (H, W), with border replicated so the output
    stays full size (we only use interior pairs in the histogram)."""
    pad = np.pad(fm, 1, mode="edge")
    kernel = np.ones((3, 3)) / 8.0
    # remove center contribution
    s = sum(
        pad[i: i + fm.shape[0], j: j + fm.shape[1]]
        for i in range(3) for j in range(3)
    )
    return (s - fm) / 8.0


def _build_mn_pairs(fm_stack: np.ndarray):
    """Stack all (m, n) = (cell, 8-neighborhood mean) pairs across frames."""
    ms, ns = [], []
    for fm in fm_stack.astype(np.float64):
        n = _neighborhood_mean(fm)
        ms.append(fm.ravel())
        ns.append(n.ravel())
    return np.concatenate(ms), np.concatenate(ns)


def twod_entropy_of_maps(
    fm_stack: np.ndarray,
    n_bins_m: int = 32,
    n_bins_n: int = 32,
    bin_edges=None,
):
    """Compute H(FM) in bits (eq 13).

    If `bin_edges` is given, use those edges (for COMPARABLE entropies
    across two distributions, e.g. baseline FM vs. residual Delta FM).
    Otherwise, derive quantile bin edges from fm_stack itself.

    Returns (H_bits, (m_edges, n_edges)).  The caller can reuse the
    returned edges when computing H on a second distribution.
    """
    ms, ns = _build_mn_pairs(fm_stack)
    if bin_edges is None:
        m_edges = np.unique(np.quantile(ms, np.linspace(0, 1, n_bins_m + 1)))
        n_edges = np.unique(np.quantile(ns, np.linspace(0, 1, n_bins_n + 1)))
    else:
        m_edges, n_edges = bin_edges

    hist, _, _ = np.histogram2d(ms, ns, bins=[m_edges, n_edges])
    P = hist / hist.sum() if hist.sum() > 0 else hist
    Pnz = P[P > 0]
    H = -float(np.sum(Pnz * np.log2(Pnz)))
    return H, (m_edges, n_edges)


# ============================================================
# 3. Residual FM and delta_i statistics
# ============================================================
def build_residual_fm_and_deltas(fm_per_traj):
    """Build per-frame (DeltaFM, delta_i) across all trajectories.

    DeltaFM(t) = FM(t) - FM(t-1)  in R^{H_f x W_f}
    delta_i(t) = ||Delta s(t)|| / ||s(t)||    (eq 12)
      where s = FM.flatten() (proxy: patch-level rep collapses to the
      same (H_f x W_f)-dim vector used for the FM entropy).
    """
    delta_fms, deltas_ratio = [], []
    for fm in fm_per_traj:                                 # (T_i, H, W)
        if fm.shape[0] < 2:
            continue
        dfm = fm[1:] - fm[:-1]                             # (T_i - 1, H, W)
        s_norm = fm[1:].reshape(fm.shape[0] - 1, -1).norm(dim=1)
        d_norm = dfm.reshape(fm.shape[0] - 1, -1).norm(dim=1)
        ratio = (d_norm / (s_norm + 1e-8)).numpy()
        delta_fms.append(dfm.numpy())
        deltas_ratio.append(ratio)
    delta_fms = np.concatenate(delta_fms, axis=0)          # (N, H, W)
    deltas_ratio = np.concatenate(deltas_ratio, axis=0)    # (N,)
    return delta_fms, deltas_ratio


# ============================================================
# 4. Main
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_episodes", type=int, default=30)
    ap.add_argument("--max_steps", type=int, default=50)
    ap.add_argument("--n_bins", type=int, default=32,
                    help="quantile bins per axis for 2D histogram")
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--update_config", action="store_true",
                    help="rewrite I1, I2, PHI_MIN, DELTA_0 in config.py")
    args = ap.parse_args()

    print("=== Step 1: Collect FetchReach trajectories ===")
    trajectories = collect_trajectories(n_episodes=args.n_episodes,
                                        max_steps=args.max_steps)

    print("\n=== Step 2: Extract Theia patch-level FM per trajectory ===")
    fm_per_traj = extract_theia_fm_per_traj(trajectories, device=args.device)

    # ------ I_i = H(FM) over all frames ------
    fm_stack = torch.cat(fm_per_traj, dim=0).numpy()       # (N, H, W)
    print(f"\n=== Step 3: 2D entropy I = H(FM)  "
          f"({args.n_bins} quantile bins) ===")
    I, baseline_edges = twod_entropy_of_maps(
        fm_stack, n_bins_m=args.n_bins, n_bins_n=args.n_bins)
    print(f"  I = H(FM) = {I:.4f} bits (per patch)  "
          f"-- max possible = {np.log2(args.n_bins ** 2):.2f} bits")

    # ------ delta_i distribution  ->  delta_0 ------
    print("\n=== Step 4: delta_i = ||Delta s||/||s||  and  delta_0 ===")
    delta_fms, deltas = build_residual_fm_and_deltas(fm_per_traj)
    percentiles = [5, 25, 50, 75, 95]
    qs = np.percentile(deltas, percentiles)
    for p, q in zip(percentiles, qs):
        print(f"  {p:3d}-percentile of delta_i: {q:.4f}")
    delta_5 = qs[0]
    delta_0 = qs[3]     # 75th percentile
    print(f"  delta_5%  = {delta_5:.4f}  (static-frame threshold)")
    print(f"  delta_0   = {delta_0:.4f}  (75th percentile, saturation)")

    # ------ phi_min = H(Delta FM | delta_i < delta_5%) / I ------
    print("\n=== Step 5: phi_min = H(Delta FM | static) / I ===")
    static_mask = deltas < delta_5
    n_static = int(static_mask.sum())
    print(f"  {n_static} / {len(deltas)} frames qualify as static "
          f"(delta_i < delta_5% = {delta_5:.4f})")
    if n_static < 10:
        print("  WARNING: too few static frames to estimate H reliably.")

    # ---- phi_min requires SHARED bin edges so H_static <= I is guaranteed.
    # Using FM's own quantile bins + extending the first/last bin to cover
    # the (much larger) range of Delta FM values.
    m_edges, n_edges = baseline_edges
    # widen left edge to -inf and right edge to +inf so Delta FM values
    # outside FM's support still fall into the extreme bins (not dropped)
    m_edges = np.concatenate([[-np.inf], m_edges[1:-1], [np.inf]])
    n_edges = np.concatenate([[-np.inf], n_edges[1:-1], [np.inf]])

    H_static, _ = twod_entropy_of_maps(
        delta_fms[static_mask], bin_edges=(m_edges, n_edges))
    print(f"  H(Delta FM | static) = {H_static:.4f} bits  "
          f"(using FM's bin edges so H_static <= I)")
    phi_min = H_static / I if I > 0 else float("nan")
    phi_min = float(np.clip(phi_min, 0.0, 1.0))            # safety clamp
    print(f"  phi_min = H_static / I = {phi_min:.4f}")

    print("\n" + "=" * 60)
    print("Summary (paper eq 12, 13)")
    print(f"  I_1 = I_2 = I = {I:.4f} bits (per-patch 2D entropy of FM)")
    print(f"  phi_min    = {phi_min:.4f}")
    print(f"  delta_0    = {delta_0:.4f}")
    print("=" * 60)

    if args.update_config:
        _rewrite_config(I=I, phi_min=phi_min, delta_0=delta_0)
        print("\n  config.py has been updated in-place.")


def _rewrite_config(I: float, phi_min: float, delta_0: float,
                    config_path: str = "config.py"):
    """Replace I1, I2, PHI_MIN, DELTA_0 with measured values."""
    with open(config_path, "r") as f:
        lines = f.readlines()
    out = []
    for line in lines:
        if line.startswith("I1 ="):
            out.append(f"I1 = {I:.4f}                       "
                       f"# bits, 2D entropy H(FM) from Theia Stage-1 data\n")
        elif line.startswith("I2 ="):
            out.append(f"I2 = {I:.4f}                       "
                       f"# same encoder -> same baseline\n")
        elif line.startswith("PHI_MIN ="):
            out.append(f"PHI_MIN = {phi_min:.4f}                    "
                       f"# H(Delta FM | delta<delta_5%) / I  (eq 12)\n")
        elif line.startswith("DELTA_0 ="):
            out.append(f"DELTA_0 = {delta_0:.4f}                    "
                       f"# 75th percentile of empirical delta_i\n")
        else:
            out.append(line)
    with open(config_path, "w") as f:
        f.writelines(out)


if __name__ == "__main__":
    main()
