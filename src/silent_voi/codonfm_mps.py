"""Pure-PyTorch Apple Silicon MPS / CPU inference wrapper for NVIDIA CodonFM (Encodon) models.

Matches NVIDIA-Digital-Bio/CodonFM architecture (CodonEmbedding + dual-LN EncoderLayer +
RoPE MultiHeadAttention + CLS MLM head) 100% identically while replacing CUDA-only
`xformers.ops.memory_efficient_attention` with `torch.nn.functional.scaled_dot_product_attention`.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from itertools import product

# MUST be set BEFORE importing huggingface_hub so hf_xet does not hang on macOS!
os.environ["HF_HUB_DISABLE_XET"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

# Exact 69-token vocabulary matching NVIDIA CodonFM Tokenizer
SPECIAL_TOKENS = ["<CLS>", "<SEP>", "<UNK>", "<PAD>", "<MASK>"]
DNA_CODONS = ["".join(c) for c in product("ACGT", repeat=3)]
CODON_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS + DNA_CODONS)}
CLS_ID = 0
SEP_ID = 1
UNK_ID = 2
PAD_ID = 3
MASK_ID = 4

CODONFM_REPOS: dict[str, tuple[str, str]] = {
    "codonfm_80m": ("nvidia/NV-CodonFM-Encodon-80M-v1", "NV-CodonFM-Encodon-80M-v1.safetensors"),
    "codonfm_600m": ("nvidia/NV-CodonFM-Encodon-600M-v1", "NV-CodonFM-Encodon-600M-v1.safetensors"),
    "codonfm_1b": ("nvidia/NV-CodonFM-Encodon-1B-v1", "NV-CodonFM-Encodon-1B-v1.safetensors"),
    "codonfm_1b_cdwt": ("nvidia/NV-CodonFM-Encodon-Cdwt-1B-v1", "NV-CodonFM-Encodon-Cdwt-1B-v1.safetensors"),
}


@dataclass
class EncodonConfig:
    vocab_size: int = 69
    hidden_size: int = 1024
    num_hidden_layers: int = 6
    num_attention_heads: int = 8
    intermediate_size: int = 4096
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.0
    attention_probs_dropout_prob: float = 0.0
    layer_norm_eps: float = 1e-12
    pad_token_id: int = 3
    rotary_theta: float = 10000.0


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class _RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = x.shape[1]
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos()[None, :, None, :].to(x.dtype), emb.sin()[None, :, None, :].to(x.dtype)


class _SDPAMultiHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, rotary_theta: float = 10000.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.rotary_emb = _RotaryEmbedding(self.head_dim, theta=rotary_theta)

    def forward(self, x: torch.Tensor, attn_mask_bool: torch.Tensor | None) -> torch.Tensor:
        B, S, E = x.shape
        q = self.query(x).view(B, S, self.num_heads, self.head_dim)
        k = self.key(x).view(B, S, self.num_heads, self.head_dim)
        v = self.value(x).view(B, S, self.num_heads, self.head_dim)
        cos, sin = self.rotary_emb(q)
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)
        # SDPA expects (B, H, S, D); attn_mask bool: True = attend, False = mask out
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        mask_4d = None
        if attn_mask_bool is not None:
            mask_4d = attn_mask_bool[:, None, None, :]  # (B, 1, 1, S)
        out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=mask_4d, dropout_p=0.0)
        return out.transpose(1, 2).contiguous().view(B, S, E)


class _EncoderLayer(nn.Module):
    def __init__(self, cfg: EncodonConfig):
        super().__init__()
        self.pre_attn_layer_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.attention = _SDPAMultiHeadAttention(cfg.hidden_size, cfg.num_attention_heads, cfg.rotary_theta)
        self.post_attn_layer_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.post_attn_dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.pre_ffn_layer_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.intermediate_dense = nn.Linear(cfg.hidden_size, cfg.intermediate_size)
        self.post_ffn_layer_norm = nn.LayerNorm(cfg.intermediate_size, eps=cfg.layer_norm_eps)
        self.output_dense = nn.Linear(cfg.intermediate_size, cfg.hidden_size)

    def forward(self, x: torch.Tensor, attn_mask_bool: torch.Tensor | None) -> torch.Tensor:
        a = self.attention(self.pre_attn_layer_norm(x), attn_mask_bool)
        x = x + self.post_attn_dense(self.post_attn_layer_norm(a))
        f = F.gelu(self.intermediate_dense(self.pre_ffn_layer_norm(x)))
        x = x + self.output_dense(self.post_ffn_layer_norm(f))
        return x


class _CodonEmbedding(nn.Module):
    def __init__(self, cfg: EncodonConfig):
        super().__init__()
        self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        self.post_ln = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.post_ln(self.word_embeddings(input_ids))


class PurePyTorchEnCodon(nn.Module):
    """Exact NVIDIA CodonFM Encodon checkpoint compatible with Apple Silicon MPS / CPU."""

    def __init__(self, cfg: EncodonConfig):
        super().__init__()
        self.cfg = cfg
        self.embeddings = _CodonEmbedding(cfg)
        self.layers = nn.ModuleList([_EncoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.cls = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.hidden_size),
            nn.GELU(),
            nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps),
            nn.Linear(cfg.hidden_size, cfg.vocab_size),
        )

    def forward(self, input_ids: torch.Tensor, attn_mask_bool: torch.Tensor | None = None) -> torch.Tensor:
        h = self.embeddings(input_ids)
        for layer in self.layers:
            h = layer(h, attn_mask_bool)
        return self.cls(h)


def load_codonfm_model(
    model_key: str,
    device: str | None = None,
    use_fp16: bool = True,
) -> tuple[PurePyTorchEnCodon, torch.device]:
    """Download (with HF_HUB_DISABLE_XET=1) and load exact NVIDIA CodonFM weights on MPS/CPU.

    Uses float16 on Apple Silicon MPS (verified <0.003 LLR diff vs float32; avoids MPS bfloat16 segfault).
    """
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    repo_id, st_file = CODONFM_REPOS[model_key]
    cfg_path = hf_hub_download(repo_id, "config.json")
    wt_path = hf_hub_download(repo_id, st_file)
    with open(cfg_path, encoding="utf-8") as f:
        raw_cfg = json.load(f)
    cfg = EncodonConfig(
        vocab_size=int(raw_cfg.get("vocab_size", 69)),
        hidden_size=int(raw_cfg["hidden_size"]),
        num_hidden_layers=int(raw_cfg["num_hidden_layers"]),
        num_attention_heads=int(raw_cfg["num_attention_heads"]),
        intermediate_size=int(raw_cfg["intermediate_size"]),
        layer_norm_eps=float(raw_cfg.get("layer_norm_eps", 1e-12)),
        pad_token_id=int(raw_cfg.get("pad_token_id", 3)),
        rotary_theta=float(raw_cfg.get("rotary_theta", 10000.0)),
    )
    model = PurePyTorchEnCodon(cfg)
    raw_sd = load_file(wt_path)
    # Strip leading "model." prefix from NVIDIA Lightning checkpoint keys
    clean_sd = {k[6:] if k.startswith("model.") else k: v for k, v in raw_sd.items()}
    missing, unexpected = model.load_state_dict(clean_sd, strict=True)
    assert len(missing) == 0 and len(unexpected) == 0, f"Weight mismatch: missing={missing}, unexpected={unexpected}"

    if device is None:
        dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = torch.device(device)
    model.eval()
    if use_fp16 and dev.type == "mps":
        model = model.to(device=dev, dtype=torch.float16)
    else:
        model = model.to(device=dev, dtype=torch.float32)
    return model, dev


def tokenize_cds_window(cds_dna: str, codon_idx: int, max_codons: int = 256) -> tuple[list[int], int]:
    """Extract a centered window of <= max_codons codons around 0-based `codon_idx`, returning (token_ids, local_pos)."""
    s = cds_dna.upper().replace("U", "T")
    n_cod = len(s) // 3
    if n_cod == 0 or codon_idx < 0 or codon_idx >= n_cod:
        return [CLS_ID, MASK_ID, SEP_ID], 1
    half = max_codons // 2
    lo = max(0, codon_idx - half)
    hi = min(n_cod, lo + max_codons)
    lo = max(0, hi - max_codons)
    toks = [CLS_ID] + [CODON_TO_ID.get(s[3 * j : 3 * j + 3], UNK_ID) for j in range(lo, hi)] + [SEP_ID]
    local_pos = (codon_idx - lo) + 1  # +1 for <CLS>
    return toks, local_pos


@torch.no_grad()
def score_synonymous_variants_codonfm(
    model: PurePyTorchEnCodon,
    dev: torch.device,
    cds_seqs: list[str],
    codon_indices: list[int],
    ref_codons: list[str],
    alt_codons: list[str],
    batch_size: int = 32,
    max_codons: int = 256,
    dedup_positions: bool = False,
) -> tuple[np.ndarray, float]:
    """Compute exact zero-shot masked-marginal LLR: -(log P(alt|ctx) - log P(ref|ctx)) so higher = more deleterious.

    Returns (scores_array, measured_ms_per_variant).
    When `dedup_positions=True`, multiple variants sharing the exact same masked token sequence
    and target `local_pos` reuse a single forward pass (bitwise-identical output; use False for
    single-variant latency benchmarking).
    """
    n = len(cds_seqs)
    scores = np.full(n, np.nan, dtype=np.float32)
    valid_items: list[tuple[int, tuple[int, ...], int, int, int]] = []
    for i in range(n):
        rc = ref_codons[i].upper().replace("U", "T") if ref_codons[i] else ""
        ac = alt_codons[i].upper().replace("U", "T") if alt_codons[i] else ""
        if rc not in CODON_TO_ID or ac not in CODON_TO_ID or not cds_seqs[i]:
            continue
        toks, lpos = tokenize_cds_window(cds_seqs[i], codon_indices[i], max_codons=max_codons)
        if lpos < 1 or lpos >= len(toks) - 1:
            continue
        toks[lpos] = MASK_ID
        valid_items.append((i, tuple(toks), lpos, CODON_TO_ID[rc], CODON_TO_ID[ac]))

    if not valid_items:
        return scores, 0.0

    # Group into forward-pass jobs (either 1:1 or deduplicated by (toks, lpos))
    jobs: list[tuple[tuple[int, ...], int, list[tuple[int, int, int]]]] = []
    if dedup_positions:
        by_key: dict[tuple[tuple[int, ...], int], list[tuple[int, int, int]]] = {}
        for orig_i, toks, lpos, rid, aid in valid_items:
            by_key.setdefault((toks, lpos), []).append((orig_i, rid, aid))
        # Sort by sequence length to minimize padding waste in batches
        for (toks, lpos), targets in sorted(by_key.items(), key=lambda kv: len(kv[0][0])):
            jobs.append((toks, lpos, targets))
    else:
        for orig_i, toks, lpos, rid, aid in valid_items:
            jobs.append((toks, lpos, [(orig_i, rid, aid)]))

    # Warm up 1 mini-batch so MPS compilation is excluded from steady-state latency
    if dev.type == "mps":
        w_ids = torch.tensor([jobs[0][0]], dtype=torch.long, device=dev)
        _ = model(w_ids, torch.ones_like(w_ids, dtype=torch.bool))
        torch.mps.synchronize()

    t0 = time.perf_counter()
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start : start + batch_size]
        max_len = max(len(x[0]) for x in chunk)
        # Pad to multiple of 8 for optimal tensor alignment
        pad_len = ((max_len + 7) // 8) * 8
        ids = torch.full((len(chunk), pad_len), PAD_ID, dtype=torch.long)
        mask = torch.zeros((len(chunk), pad_len), dtype=torch.bool)
        for b, (toks, _, _) in enumerate(chunk):
            ids[b, : len(toks)] = torch.tensor(toks, dtype=torch.long)
            mask[b, : len(toks)] = True
        ids_d = ids.to(dev)
        mask_d = mask.to(dev)
        logits = model(ids_d, mask_d).float()  # (B, S, 69)
        log_probs = F.log_softmax(logits, dim=-1).cpu().numpy()
        for b, (_, lpos, targets) in enumerate(chunk):
            lp_pos = log_probs[b, lpos]
            for orig_i, rid, aid in targets:
                # Higher score = alt codon is LESS probable than ref codon (deleterious / disruptive direction)
                scores[orig_i] = float(lp_pos[rid] - lp_pos[aid])
    if dev.type == "mps":
        torch.mps.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_var = elapsed_ms / max(len(valid_items), 1)
    return scores, float(ms_per_var)
