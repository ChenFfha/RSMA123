"""
patch_splitter_tokens.py -- Add missing `tokens_stage1` (4-D Theia token grids)
to an existing IB splitter checkpoint, WITHOUT re-training the splitter.

Why: env-side 2D entropy (eq 12) calibration needs the pre-pool (N, Hf, Wf, Q)
token grid, but older ckpts only stored the mean-pooled (N, Q) `s_stage1`. The
mean-pool is irreversible, so we re-collect FetchReach frames + run Theia with
the same `data_seed` as the original ckpt, and splice `tokens_stage1` in.

Usage:
  python patch_splitter_tokens.py --ckpt checkpoints/ib_splitter.pt \
                                  --n_episodes 40 --max_steps 50
"""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import torch

from pretrain_splitter import (
    collect_fetch_data,
    extract_theia_features,
    _subsample_tokens,
    set_full_determinism,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/ib_splitter.pt")
    ap.add_argument("--n_episodes", type=int, default=40,
                    help="must match what pretrain_splitter used originally "
                         "(default 40, matching the canonical config)")
    ap.add_argument("--max_steps", type=int, default=50)
    ap.add_argument("--tokens_cap", type=int, default=1000,
                    help="cap on frames saved (each ~300KB for Theia-Small)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--force", action="store_true",
                    help="overwrite tokens_stage1 even if already present")
    args = ap.parse_args()

    print(f"Loading ckpt: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    if ckpt.get("tokens_stage1") is not None and not args.force:
        print("  tokens_stage1 already present; pass --force to overwrite.")
        return

    data_seed = ckpt.get("data_seed", 0)
    # `max_steps` was saved in newer ckpts; fall back to CLI default otherwise.
    max_steps = ckpt.get("max_steps", args.max_steps)
    n_samples_orig = ckpt.get("n_samples")

    print(f"  data_seed={data_seed}  n_episodes={args.n_episodes}  "
          f"max_steps={max_steps}")
    if n_samples_orig is not None:
        expected = args.n_episodes * max_steps
        print(f"  original n_samples={n_samples_orig} "
              f"(this patch will collect ~{expected} frames; only affects "
              f"bin-edge quantile fidelity, not the already-saved s_stage1)")

    # CRITICAL: same data_seed ⇒ the collected tokens_stage1 is frame-wise
    # identical (modulo mean-pool) to the original s_stage1. bin edges from
    # this pass therefore match what pretrain_splitter would have produced.
    set_full_determinism(data_seed)

    print("\n=== Collect FetchReach trajectories ===")
    images, _ = collect_fetch_data(args.n_episodes, max_steps)
    print(f"  collected {len(images)} frames")

    print("\n=== Extract Theia features (tokens only) ===")
    _, tokens = extract_theia_features(
        images, device=args.device, return_tokens=True,
    )
    print(f"  tokens shape: {tuple(tokens.shape)}")

    tokens_capped = _subsample_tokens(tokens, args.tokens_cap)
    ckpt["tokens_stage1"] = tokens_capped
    print(f"  capped tokens_stage1 to {tuple(tokens_capped.shape)} "
          f"(tokens_cap={args.tokens_cap})")

    # Sanity: verify mean-pool matches the original s_stage1 (both derive from
    # the same frames & seed). If they diverge, the patch is inconsistent.
    if "s_stage1" in ckpt and ckpt["s_stage1"] is not None:
        s_full = tokens.mean(dim=(1, 2)).cpu().float()    # (N, Q)
        s_orig = ckpt["s_stage1"].cpu().float()
        n_match = min(s_full.shape[0], s_orig.shape[0])
        mae = (s_full[:n_match] - s_orig[:n_match]).abs().mean().item()
        print(f"  sanity: mean(tokens) vs s_stage1 MAE = {mae:.3e} "
              f"(expect ~0 if data_seed matches)")

    torch.save(ckpt, args.ckpt)
    print(f"\nPatched in place: {args.ckpt}")
    print(f"  now contains tokens_stage1 "
          f"{tuple(ckpt['tokens_stage1'].shape)} — re-run train.py and the "
          f"'no bin edges registered' warnings should disappear.")


if __name__ == "__main__":
    main()
