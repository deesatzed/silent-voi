"""Pure-PyTorch Apple Silicon MPS / CPU inference wrapper for OpenSpliceAI MANE models
(Chao et al., Nature Communications 2025; Jaganathan et al., Cell 2019 architecture).

Scores official MANE 80nt and 400nt dilated residual CNN weights (`model_80nt_rs10.pt`,
`model_400nt_rs10.pt`) and computes standard SpliceAI max delta score:
max(DS_AG, DS_AL, DS_DG, DS_DL) over a +/-50 bp window centered on the variant.
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OPENSPLICEAI_SPECS: dict[str, tuple[list[int], list[int], str]] = {
    "openspliceai_80nt": (
        [11, 11, 11, 11],
        [1, 1, 1, 1],
        "model_80nt_rs10.pt",
    ),
    "openspliceai_400nt": (
        [11, 11, 11, 11, 11, 11, 11, 11],
        [1, 1, 1, 1, 4, 4, 4, 4],
        "model_400nt_rs10.pt",
    ),
}

_LUT = np.zeros((256, 4), dtype=np.float32)
_LUT[ord("A")] = [1.0, 0.0, 0.0, 0.0]
_LUT[ord("C")] = [0.0, 1.0, 0.0, 0.0]
_LUT[ord("G")] = [0.0, 0.0, 1.0, 0.0]
_LUT[ord("T")] = [0.0, 0.0, 0.0, 1.0]
_LUT[ord("U")] = [0.0, 0.0, 0.0, 1.0]


class ResidualUnit(nn.Module):
    def __init__(self, l: int, w: int, ar: int):
        super().__init__()
        self.batchnorm1 = nn.BatchNorm1d(l)
        self.batchnorm2 = nn.BatchNorm1d(l)
        self.relu1 = nn.LeakyReLU(0.1)
        self.relu2 = nn.LeakyReLU(0.1)
        self.conv1 = nn.Conv1d(l, l, w, dilation=ar, padding=(w - 1) * ar // 2)
        self.conv2 = nn.Conv1d(l, l, w, dilation=ar, padding=(w - 1) * ar // 2)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.conv1(self.relu1(self.batchnorm1(x)))
        out = self.conv2(self.relu2(self.batchnorm2(out)))
        return x + out, y


class Cropping1D(nn.Module):
    def __init__(self, cropping: tuple[int, int]):
        super().__init__()
        self.cropping = cropping

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, self.cropping[0] : -self.cropping[1]] if self.cropping[1] > 0 else x[:, :, self.cropping[0] :]


class Skip(nn.Module):
    def __init__(self, l: int):
        super().__init__()
        self.conv = nn.Conv1d(l, l, 1)

    def forward(self, x: torch.Tensor, y: torch.Tensor | int) -> tuple[torch.Tensor, torch.Tensor]:
        return x, self.conv(x) + y


class OpenSpliceAINet(nn.Module):
    def __init__(self, L: int, W: list[int], AR: list[int]):
        super().__init__()
        self.initial_conv = nn.Conv1d(4, L, 1)
        self.initial_skip = Skip(L)
        self.residual_units = nn.ModuleList()
        for i, (w, r) in enumerate(zip(W, AR)):
            self.residual_units.append(ResidualUnit(L, w, r))
            if (i + 1) % 4 == 0:
                self.residual_units.append(Skip(L))
        self.final_conv = nn.Conv1d(L, 3, 1)
        self.CL = int(2 * sum(r * (w - 1) for w, r in zip(W, AR)))
        self.crop = Cropping1D((self.CL // 2, self.CL // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.initial_conv(x)
        x, skip = self.initial_skip(x, 0)
        for m in self.residual_units:
            x, skip = m(x, skip)
        out = self.final_conv(self.crop(skip))
        return F.softmax(out, dim=1)


def load_openspliceai_model(
    model_key: str,
    weights_dir: str = "/Volumes/WS4TB/silent_voi/data/raw/openspliceai",
    device: str | None = None,
) -> tuple[OpenSpliceAINet, torch.device]:
    W, AR, fname = OPENSPLICEAI_SPECS[model_key]
    wt_path = os.path.join(weights_dir, fname)
    assert os.path.exists(wt_path), f"Missing OpenSpliceAI weights: {wt_path}"
    model = OpenSpliceAINet(32, W, AR)
    sd = torch.load(wt_path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert len(missing) == 0 and len(unexpected) == 0, f"OpenSpliceAI mismatch: {missing} / {unexpected}"
    dev = torch.device(device) if device else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.eval()
    model = model.to(dev)
    return model, dev


def _encode_centered_batch(seqs: list[str], offsets: list[int], total_len: int) -> np.ndarray:
    """One-hot encode sequences centered at `offsets[i]` into shape (B, 4, total_len), N-padded with 0."""
    B = len(seqs)
    half = total_len // 2
    out = np.zeros((B, total_len, 4), dtype=np.float32)
    for b, (seq, off) in enumerate(zip(seqs, offsets)):
        if not seq or off < 0:
            continue
        s = seq.upper().encode("ascii", errors="ignore")
        L = len(s)
        # Map seq[off] -> out[b, half]
        src_lo = max(0, off - half)
        src_hi = min(L, off + (total_len - half))
        dst_lo = half - (off - src_lo)
        dst_hi = dst_lo + (src_hi - src_lo)
        if src_hi > src_lo:
            arr = np.frombuffer(s[src_lo:src_hi], dtype=np.uint8)
            out[b, dst_lo:dst_hi, :] = _LUT[arr]
    return np.transpose(out, (0, 2, 1))  # (B, 4, total_len)


@torch.no_grad()
def score_variants_openspliceai(
    model: OpenSpliceAINet,
    dev: torch.device,
    ref_seqs: list[str],
    alt_seqs: list[str],
    var_offsets: list[int],
    delta_radius: int = 50,
    batch_size: int = 256,
) -> tuple[np.ndarray, float]:
    """Compute SpliceAI max delta score max(DS_AG, DS_AL, DS_DG, DS_DL) over +/-delta_radius bp.

    Returns (max_delta_scores, measured_ms_per_variant).
    """
    n = len(ref_seqs)
    SL = 2 * delta_radius + 1
    total_len = SL + model.CL
    scores = np.full(n, np.nan, dtype=np.float32)

    # Warm up MPS kernel
    if n > 0 and dev.type == "mps":
        w_x = torch.zeros((2, 4, total_len), dtype=torch.float32, device=dev)
        _ = model(w_x)
        torch.mps.synchronize()

    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        r_np = _encode_centered_batch(ref_seqs[start:end], var_offsets[start:end], total_len)
        a_np = _encode_centered_batch(alt_seqs[start:end], var_offsets[start:end], total_len)
        r_t = torch.from_numpy(r_np).to(dev)
        a_t = torch.from_numpy(a_np).to(dev)
        p_r = model(r_t).cpu().numpy()  # (B, 3, SL)
        p_a = model(a_t).cpu().numpy()  # (B, 3, SL)
        # Channel 1 = acceptor, channel 2 = donor; max absolute gain/loss across +/-delta_radius
        diff = np.abs(p_a[:, 1:, :] - p_r[:, 1:, :])  # (B, 2, SL)
        max_ds = np.max(diff, axis=(1, 2))
        for b in range(end - start):
            if ref_seqs[start + b] and var_offsets[start + b] >= 0:
                scores[start + b] = float(max_ds[b])
    if dev.type == "mps":
        torch.mps.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return scores, float(elapsed_ms / max(n, 1))
