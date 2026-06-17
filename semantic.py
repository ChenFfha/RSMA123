"""
semantic.py -- Theia encoder wrapper, differential transmission, soft fusion.

Implements:
  * Theia ViT-Small encoder (placeholder generating random features of correct dim)
  * Differential transmission  (eq 14, Section II.C)
  * Soft fusion                (eq 25)
  * Predictive compensation    (eq 24)
  * Transmission mode decision (eq 26)
  * Novelty factor             (eq 17)
"""

import torch
import torch.nn as nn

import config as cfg
from channel_model import semantic_similarity


# ========================================================================
# Theia encoder
# ========================================================================
# Image preprocessing constants (ImageNet, matches what Theia was trained with).
_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def preprocess_rgb(img_uint8: torch.Tensor) -> torch.Tensor:
    """(B, H, W, 3) uint8 → (B, 3, 224, 224) float in [0, 1].

    Expects `img_uint8` already at 224×224 (matches `mujoco.Renderer(224,224)`);
    callers that render at other sizes must resize themselves.

    We only rescale to [0, 1]; Theia's internal ViT processor applies
    ImageNet mean/std normalisation. Applying it here as well triggers a
    PIL-range check failure on transformers >= 4.57 (processor rejects
    float tensors outside [0, 1]).
    """
    x = img_uint8.float().div_(255.0)                  # (B, H, W, 3) in [0,1]
    x = x.permute(0, 3, 1, 2).contiguous()             # (B, 3, H, W)
    return x


class TheiaEncoder(nn.Module):
    """Frozen Theia ViT-Small semantic encoder with a placeholder fallback.

    Modes:
      use_real=True  (default): load real Theia from HuggingFace, use
          `forward_feature(x).mean(dim=1)` — matches what pretrain_splitter,
          fit_eps_vs_L, and the Stage-1 bin-edge calibration all see.
      use_real=False: random linear projection on a 128×128 image. Kept only
          for CI / no-network environments; runtime entropy/ε are degenerate.

    Input shapes differ per mode:
      real:        (B, 3, 224, 224) float, ImageNet-normalised
      placeholder: (B, 3, 128, 128) float, unspecified scaling
    """

    MODEL_ID = "theaiinstitute/theia-small-patch16-224-cdiv"

    def __init__(
        self,
        output_dim: int = cfg.Q,
        use_real: bool = True,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.output_dim = output_dim
        self.use_real = use_real

        if use_real:
            from pretrain_splitter import _patch_transformers_for_theia
            _patch_transformers_for_theia()
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(
                self.MODEL_ID, trust_remote_code=True,
            ).to(device).eval()
            for p in self.model.parameters():
                p.requires_grad = False
        else:
            self.proj = nn.Sequential(
                nn.Flatten(),
                nn.Linear(3 * 128 * 128, 512),
                nn.ReLU(),
                nn.Linear(512, output_dim),
            )
            for p in self.parameters():
                p.requires_grad = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_real:
            f = self.model.forward_feature(x)          # (B, T, D)
            return f.mean(dim=1)                        # (B, D)
        return self.proj(x)

    @torch.no_grad()
    def forward_with_tokens(
        self, x: torch.Tensor,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Return (s, tokens):
            s:      (B, D)        — spatial mean-pooled feature (for codec/RL)
            tokens: (B, Hf, Wf, D) — pre-pool 2D token grid (for 2D entropy I)
        """
        if self.use_real:
            f = self.model.forward_feature(x)           # (B, T, D), T=Hf*Wf
            B, T, D = f.shape
            Hf, Wf = cfg.THEIA_HF, cfg.THEIA_WF
            assert T == Hf * Wf, (
                f"Theia returned T={T} tokens but cfg.THEIA_HF*WF={Hf*Wf}"
            )
            tokens = f.view(B, Hf, Wf, D)
            s = f.mean(dim=1)
            return s, tokens
        # Placeholder: synthesise a plausible (B, Hf, Wf, D) token grid from
        # the projected feature so `tokens.mean((1,2)) == s`, giving downstream
        # code a self-consistent (degenerate) fallback.
        s = self.proj(x)                                # (B, D)
        B, D = s.shape
        Hf, Wf = cfg.THEIA_HF, cfg.THEIA_WF
        tokens = s.view(B, 1, 1, D).expand(B, Hf, Wf, D).contiguous()
        return s, tokens

    @torch.no_grad()
    def encode_random(self, batch: int = 1, device: torch.device = torch.device("cpu")) -> torch.Tensor:
        """Emit random features — only for tests / bring-up with no renderer."""
        return torch.randn(batch, self.output_dim, device=device)

    @torch.no_grad()
    def encode_random_with_tokens(
        self, batch: int = 1, device: torch.device = torch.device("cpu"),
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Random (s, tokens) for tests. `s == tokens.mean((1,2))` holds."""
        Hf, Wf = cfg.THEIA_HF, cfg.THEIA_WF
        tokens = torch.randn(batch, Hf, Wf, self.output_dim, device=device)
        s = tokens.mean(dim=(1, 2))
        return s, tokens


# ========================================================================
# Differential transmission manager
# ========================================================================
class DifferentialTransmission:
    """
    Manages differential / reference transmission mode per plant.

    Reference mode (d=1): transmit full s_i(t), reset reference.
    Differential mode (d=0): transmit residual Delta s_i(t) = s_i(t) - s_i(t-1).

    Reconstruction at C-PLC (eq 14):
      hat_s_i(t) = s_i^ref + sum_{tau} Delta_hat_s_i(tau)
    """

    def __init__(self, Q: int = cfg.Q, epsilon_th: float = cfg.EPSILON_TH):
        self.Q = Q
        self.epsilon_th = epsilon_th

        # Per-plant state (initialised on first call)
        self.s_prev = {}          # sender-side previous features
        self.s_ref = {}           # receiver-side cached reference
        self.s_accumulated = {}   # receiver-side accumulated reconstruction
        self.last_success = {}    # whether last slot decoded successfully
        self.last_residual = {}   # last decoded residual (for prediction)

    def reset(self, plant_ids=(1, 2)):
        """Reset internal state for new episode."""
        for pid in plant_ids:
            self.s_prev[pid] = None
            self.s_ref[pid] = None
            self.s_accumulated[pid] = None
            self.last_success[pid] = True
            self.last_residual[pid] = None

    def decide_mode(
        self,
        plant_id: int,
        epsilon_val: float,
    ) -> int:
        """
        Transmission mode decision  (eq 26).
        d = 1 (reference) if epsilon < epsilon_th or last slot failed.
        d = 0 (differential) otherwise.
        """
        if self.s_prev.get(plant_id) is None:
            return 1  # first slot: always reference
        if epsilon_val < self.epsilon_th:
            return 1
        if not self.last_success.get(plant_id, True):
            return 1
        return 0

    def prepare_transmission(
        self,
        plant_id: int,
        s_t: torch.Tensor,
        d: int,
    ) -> torch.Tensor:
        """
        Prepare the signal to transmit.

        Args:
            plant_id: 1 or 2
            s_t: (batch, Q) current semantic features
            d: transmission mode (0=differential, 1=reference)

        Returns:
            signal: (batch, Q) -- either full feature or residual
        """
        if d == 1 or self.s_prev.get(plant_id) is None:
            # Reference mode
            signal = s_t
        else:
            # Differential mode: Delta s = s(t) - s(t-1)
            signal = s_t - self.s_prev[plant_id]

        self.s_prev[plant_id] = s_t.detach().clone()
        return signal

    def receive_and_reconstruct(
        self,
        plant_id: int,
        s_decoded: torch.Tensor,
        d: int,
        success: bool,
        epsilon_val: float,
        s_pred: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Receiver-side reconstruction with soft fusion.

        Args:
            s_decoded: (batch, Q) channel-decoded output
            d: transmission mode that was used
            success: whether SIC decoding succeeded
            epsilon_val: semantic similarity for soft fusion weight
            s_pred: (batch, Q) predicted semantic from eq 24 (optional)

        Returns:
            s_hat: (batch, Q) recovered semantic feature (post-fusion)
        """
        if d == 1:
            # Reference mode: direct decode
            s_dec = s_decoded
            # Reset reference
            if success:
                self.s_ref[plant_id] = s_dec.detach().clone()
                self.s_accumulated[plant_id] = s_dec.detach().clone()
        else:
            # Differential mode: accumulate residual
            delta_hat = s_decoded
            if self.s_accumulated.get(plant_id) is not None:
                s_dec = self.s_accumulated[plant_id] + delta_hat
            else:
                s_dec = delta_hat
            if success:
                self.s_accumulated[plant_id] = s_dec.detach().clone()

        # Store decoded residual for prediction
        if self.last_residual.get(plant_id) is not None and d == 0:
            self.last_residual[plant_id] = s_decoded.detach().clone()
        else:
            self.last_residual[plant_id] = torch.zeros_like(s_decoded)

        # Soft fusion  (eq 25)
        eps_w = epsilon_val if isinstance(epsilon_val, float) else epsilon_val.item()
        if s_pred is not None:
            s_hat = eps_w * s_dec + (1.0 - eps_w) * s_pred
        else:
            s_hat = s_dec

        self.last_success[plant_id] = success
        return s_hat


# ========================================================================
# Predictive semantic compensation  (eq 24)
# ========================================================================
def predict_semantic(
    s_hat_prev: torch.Tensor,
    delta_hat_prev: torch.Tensor,
) -> torch.Tensor:
    """
    s_pred(t) = hat_s(t-1) + Delta_hat_s(t-1)   (eq 24)
    Linear extrapolation from receiver-side history.
    """
    if delta_hat_prev is None:
        return s_hat_prev
    return s_hat_prev + delta_hat_prev


# ------------------------------------------------------------------------
# (The phi-novelty path has been removed: per-slot semantic information
# I_i(t) is now computed directly via channel_model.compute_I_per_slot,
# eliminating the phi_min / delta_0 hyperparameters whose literal
# definition in eq (12) is not self-consistent.)
# ------------------------------------------------------------------------
