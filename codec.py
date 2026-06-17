"""
codec.py -- Channel encoder/decoder MLPs (eqs 3-5).

Channel encoders f_k:  MLP (Q_k -> L_max=256)  with power normalisation
Channel decoders g_k:  MLP (L_max -> Q_k)

Three streams:
  f_{1,1}: R^{Q1} -> R^L      (outer sub-stream of U1)
  f_{1,2}: R^{Q2} -> R^L      (inner sub-stream of U1)
  f_2:     R^Q   -> R^L       (stream of U2)
  g_{1,1}: R^L   -> R^{Q1}
  g_{1,2}: R^L   -> R^{Q2}
  g_2:     R^L   -> R^Q
"""

import torch
import torch.nn as nn

import config as cfg


class PowerNormLayer(nn.Module):
    """
    Normalise the output so that E[||x||^2] = L.
    Per-sample normalisation: x_out = sqrt(L) * x / ||x||
    """

    def __init__(self, L: int = cfg.L_MAX):
        super().__init__()
        self.L = L

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.norm(x, dim=-1, keepdim=True) + 1e-8
        return x * (self.L ** 0.5) / norm


class ChannelEncoder(nn.Module):
    """MLP channel encoder with power normalisation."""

    def __init__(self, input_dim: int, L: int = cfg.L_MAX, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, L),
            PowerNormLayer(L),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """
        Args:
            s: (batch, input_dim)
        Returns:
            s_bar: (batch, L)  power-normalised
        """
        return self.net(s)


class ChannelDecoder(nn.Module):
    """MLP channel decoder."""

    def __init__(self, output_dim: int, L: int = cfg.L_MAX, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(L, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, s_bar: torch.Tensor) -> torch.Tensor:
        """
        Args:
            s_bar: (batch, L) received (noisy) encoded vector
        Returns:
            s_hat: (batch, output_dim) decoded semantic features
        """
        return self.net(s_bar)


class SemanticCodecSet(nn.Module):
    """Bundles six (stream, mode) encoder-decoder pairs.

    One codec per transmitted distribution -- (s, Δs) have very different
    scales (PowerNorm masks this at the encoder output, so a single decoder
    cannot invert both distributions). Keys follow "<stream>_<mode>":
        enc_11_ref,  dec_11_ref    enc_11_diff, dec_11_diff
        enc_12_ref,  dec_12_ref    enc_12_diff, dec_12_diff
        enc_2_ref,   dec_2_ref     enc_2_diff,  dec_2_diff
    """

    def __init__(self):
        super().__init__()
        dims = {"11": cfg.Q1, "12": cfg.Q2, "2": cfg.Q}
        for stream, D in dims.items():
            for mode in ("ref", "diff"):
                setattr(self, f"enc_{stream}_{mode}", ChannelEncoder(D))
                setattr(self, f"dec_{stream}_{mode}", ChannelDecoder(D))

    # ---- Convenience dispatchers ------------------------------------
    def enc(self, stream: str, mode: str) -> nn.Module:
        return getattr(self, f"enc_{stream}_{mode}")

    def dec(self, stream: str, mode: str) -> nn.Module:
        return getattr(self, f"dec_{stream}_{mode}")

    def load_and_freeze(self, ckpt_path: str, map_location=None) -> None:
        """Load codec parameters from a pretrain_codec.py checkpoint and
        freeze everything. After this call, the codec is deterministic and
        fit_eps_vs_L's Gompertz parameters agree with runtime behaviour.
        """
        ckpt = torch.load(ckpt_path, map_location=map_location or "cpu",
                          weights_only=False)
        if "codec_state_dict" not in ckpt:
            raise KeyError(
                f"{ckpt_path!r} is not a codec checkpoint (no "
                "'codec_state_dict' key). Run pretrain_codec.py first.")
        self.load_state_dict(ckpt["codec_state_dict"])
        for p in self.parameters():
            p.requires_grad = False
        self.eval()
