#!/usr/bin/env python3
"""
Sarvam VLM inference on MLX.

Self-contained script: copies vision encoder code from Qwen2.5 VL (no mlx_vlm dependency).
Uses nemotron_h from mlx_lm for the language model backbone.

Usage:
    conda activate mlx_env
    python run_vlm.py --image photo.jpg --prompt "Describe this image."
    python run_vlm.py --image photo.jpg --prompt "What do you see?" --max-tokens 512
"""

import argparse
import json
import math
import glob
import time
from pathlib import Path
from typing import Optional, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

# -- LM components from mlx_lm (local project) --
from mlx_lm.models import nemotron_h
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import KVCache, MambaCache


# ================================================================
#  Vision Encoder  (Qwen 2.5-VL style, merger removed)
# ================================================================

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return mx.concatenate([-x2, x1], axis=-1)


def apply_rotary_pos_emb_vision(tensor, freqs):
    orig_dtype = tensor.dtype
    cos = mx.cos(freqs)
    sin = mx.sin(freqs)
    cos = mx.expand_dims(mx.expand_dims(cos, 1), 0)
    sin = mx.expand_dims(mx.expand_dims(sin, 1), 0)
    cos = mx.tile(cos, (1, 1, 1, 2))
    sin = mx.tile(sin, (1, 1, 1, 2))
    return ((tensor * cos) + (rotate_half(tensor) * sin)).astype(orig_dtype)


class VisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def __call__(self, seqlen):
        inv_freq = 1.0 / (
            self.theta ** (mx.arange(0, self.dim, 2, dtype=mx.float32) / self.dim)
        )
        seq = mx.arange(int(seqlen.item()), dtype=inv_freq.dtype)
        return mx.outer(seq, inv_freq)


class PatchEmbed(nn.Module):
    def __init__(self, patch_size=14, temporal_patch_size=2, in_channels=3,
                 hidden_size=1280):
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.hidden_size = hidden_size
        kernel = [temporal_patch_size, patch_size, patch_size]
        self.proj = nn.Conv3d(in_channels, hidden_size,
                              kernel_size=kernel, stride=kernel, bias=False)

    def __call__(self, x):
        x = x.reshape(-1, self.in_channels, self.temporal_patch_size,
                       self.patch_size, self.patch_size)
        x = x.moveaxis(1, 4)  # -> (N, D, H, W, C)  channels-last for MLX
        x = self.proj(x)
        return x.reshape(-1, self.hidden_size)


class VisionAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def __call__(self, x, cu_seqlens, rotary_pos_emb=None):
        seq_length = x.shape[0]
        qkv = (self.qkv(x)
               .reshape(seq_length, 3, self.num_heads, -1)
               .transpose(1, 0, 2, 3))
        q, k, v = mx.split(qkv, 3)

        q = apply_rotary_pos_emb_vision(mx.expand_dims(q, 0), rotary_pos_emb)[0]
        k = apply_rotary_pos_emb_vision(mx.expand_dims(k, 0), rotary_pos_emb)[0]

        mask = mx.full((1, seq_length, seq_length),
                       mx.finfo(q.dtype).min, dtype=q.dtype)
        for i in range(1, len(cu_seqlens)):
            s, e = int(cu_seqlens[i - 1]), int(cu_seqlens[i])
            mask[..., s:e, s:e] = 0

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(seq_length, -1)
        return self.proj(out)


class VisionMLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim)
        self.up_proj = nn.Linear(dim, hidden_dim)
        self.down_proj = nn.Linear(hidden_dim, dim)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class VisionBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, intermediate_size):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=1e-6)
        self.norm2 = nn.RMSNorm(hidden_size, eps=1e-6)
        self.attn = VisionAttention(dim=hidden_size, num_heads=num_heads)
        self.mlp = VisionMLP(dim=hidden_size, hidden_dim=intermediate_size)

    def __call__(self, h, cu_seqlens, rotary_pos_emb):
        h = h + self.attn(self.norm1(h), cu_seqlens=cu_seqlens,
                          rotary_pos_emb=rotary_pos_emb)
        h = h + self.mlp(self.norm2(h))
        return h


class VisionEncoder(nn.Module):
    """Qwen 2.5-VL vision encoder **without** the PatchMerger.

    Sarvam replaces the merger with its own projection head.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.hidden_size = cfg["hidden_size"]          # 1280
        self.num_heads = cfg["num_heads"]              # 16
        self.intermediate_size = cfg["intermediate_size"]  # 3420
        self.depth = cfg["depth"]                      # 32
        self.patch_size = cfg["patch_size"]            # 14
        self.temporal_patch_size = cfg["temporal_patch_size"]  # 2
        self.in_channels = cfg["in_channels"]          # 3
        self.spatial_merge_size = cfg["spatial_merge_size"]  # 2
        self.window_size = cfg["window_size"]          # 112
        self.fullatt_block_indexes = cfg["fullatt_block_indexes"]  # [7,15,23,31]

        self.spatial_merge_unit = self.spatial_merge_size ** 2  # 4
        head_dim = self.hidden_size // self.num_heads
        self.rotary_pos_emb = VisionRotaryEmbedding(head_dim // 2)

        self.patch_embed = PatchEmbed(
            patch_size=self.patch_size,
            temporal_patch_size=self.temporal_patch_size,
            in_channels=self.in_channels,
            hidden_size=self.hidden_size,
        )
        self.blocks = [
            VisionBlock(self.hidden_size, self.num_heads, self.intermediate_size)
            for _ in range(self.depth)
        ]

    # -- positional helpers (unchanged from Qwen 2.5 VL) --

    def rot_pos_emb(self, grid_thw):
        pos_ids = []
        for t, h, w in grid_thw.tolist():
            t, h, w = int(t), int(h), int(w)
            hpos = mx.expand_dims(mx.arange(h), 1)
            hpos = mx.repeat(hpos, w, axis=1)
            hpos = hpos.reshape(
                h // self.spatial_merge_size, self.spatial_merge_size,
                w // self.spatial_merge_size, self.spatial_merge_size,
            )
            hpos = mx.transpose(hpos, (0, 2, 1, 3)).flatten()

            wpos = mx.expand_dims(mx.arange(w), 0)
            wpos = mx.repeat(wpos, h, axis=0)
            wpos = wpos.reshape(
                h // self.spatial_merge_size, self.spatial_merge_size,
                w // self.spatial_merge_size, self.spatial_merge_size,
            )
            wpos = mx.transpose(wpos, (0, 2, 1, 3)).flatten()

            stacked = mx.stack([hpos, wpos], axis=-1)
            pos_ids.append(mx.tile(stacked, (t, 1)))

        pos_ids = mx.concatenate(pos_ids, axis=0)
        max_grid = mx.max(grid_thw[:, 1:])
        full_emb = self.rotary_pos_emb(max_grid)
        return full_emb[pos_ids].reshape(pos_ids.shape[0], -1)

    def get_window_index(self, grid_thw):
        window_index: list = []
        cu_window_seqlens: list = [0]
        win_id = 0
        vit_win = self.window_size // self.spatial_merge_size // self.patch_size

        for grid_t, grid_h, grid_w in grid_thw.tolist():
            grid_t, grid_h, grid_w = int(grid_t), int(grid_h), int(grid_w)
            lh = grid_h // self.spatial_merge_size
            lw = grid_w // self.spatial_merge_size
            idx = mx.arange(grid_t * lh * lw).reshape(grid_t, lh, lw)

            pad_h = (vit_win - lh % vit_win) % vit_win
            pad_w = (vit_win - lw % vit_win) % vit_win
            nh = (lh + pad_h) // vit_win
            nw = (lw + pad_w) // vit_win

            idx_pad = mx.pad(idx, ((0, 0), (0, pad_h), (0, pad_w)),
                             mode="constant", constant_values=-100)
            idx_pad = idx_pad.reshape(grid_t, nh, vit_win, nw, vit_win)
            idx_pad = mx.transpose(idx_pad, (0, 1, 3, 2, 4)).reshape(
                grid_t, nh * nw, vit_win, vit_win)

            seqlens = mx.sum(idx_pad != -100, axis=(2, 3)).reshape(-1)
            flat = np.array(idx_pad.reshape(-1))
            keep = np.where(flat != -100)[0].tolist()
            idx_new = idx_pad.reshape(-1)[keep]

            window_index.append(idx_new + win_id)
            cu_tmp = (mx.cumsum(seqlens, axis=0) * self.spatial_merge_unit
                      + cu_window_seqlens[-1])
            cu_window_seqlens.extend(cu_tmp.tolist())
            win_id += grid_t * lh * lw

        window_index = mx.concatenate(window_index, axis=0)
        cu_window_seqlens = mx.array(cu_window_seqlens, dtype=mx.int32)
        return window_index, cu_window_seqlens

    # -- forward --

    def __call__(self, pixel_values: mx.array, grid_thw: mx.array):
        """Returns (hidden_states, window_index).

        hidden_states: (seq_len, hidden_size)  -- *before* any merging
        window_index : needed to undo the windowed reordering after projection
        """
        h = self.patch_embed(pixel_values)
        rope = self.rot_pos_emb(grid_thw)
        window_index, cu_win = self.get_window_index(grid_thw)

        # deduplicate cu_window_seqlens
        seen: set = set()
        keep: list = []
        for i, v in enumerate(cu_win.tolist()):
            if v not in seen:
                seen.add(v)
                keep.append(i)
        cu_win = cu_win[mx.array(keep, dtype=mx.int32)]

        seq_len = h.shape[0]
        # reorder by window
        h = h.reshape(seq_len // self.spatial_merge_unit,
                      self.spatial_merge_unit, -1)
        h = h[window_index, :, :]
        h = h.reshape(seq_len, -1)
        rope = rope.reshape(seq_len // self.spatial_merge_unit,
                            self.spatial_merge_unit, -1)
        rope = rope[window_index, :, :]
        rope = rope.reshape(seq_len, -1)

        # full-attention cu_seqlens (per-image boundaries)
        cu_full: list = []
        for i in range(grid_thw.shape[0]):
            sl = grid_thw[i, 1] * grid_thw[i, 2]
            cu_full.append(mx.repeat(sl, int(grid_thw[i, 0].item())))
        cu_full = mx.concatenate(cu_full)
        cu_full = mx.pad(mx.cumsum(cu_full.astype(mx.int32), axis=0),
                         (1, 0), mode="constant", constant_values=0)

        for idx, blk in enumerate(self.blocks):
            cu = cu_full if idx in self.fullatt_block_indexes else cu_win
            h = blk(h, cu_seqlens=cu, rotary_pos_emb=rope)

        return h, window_index


# ================================================================
#  Sarvam Vision Projection
# ================================================================

class SarvamVisionProjection(nn.Module):
    """
    input_layernorm  (1280)
    spatial-merge    (4 tokens  →  5120)
    mm_input_proj    Linear(5120→5120) + GELU
    mm_output_proj   Linear(5120→2560)
    """

    def __init__(self, vision_dim: int = 1280, text_dim: int = 2560,
                 spatial_merge_size: int = 2):
        super().__init__()
        self.spatial_merge_size = spatial_merge_size
        merge_unit = spatial_merge_size ** 2
        self.merged_dim = vision_dim * merge_unit          # 5120

        self.input_layernorm = nn.LayerNorm(vision_dim)    # weight+bias (1280)
        self.mm_input_projection = nn.Linear(self.merged_dim, self.merged_dim)
        self.mm_output_projection = nn.Linear(self.merged_dim, text_dim)

    def __call__(self, x: mx.array) -> mx.array:
        # x: (seq_len, vision_dim)
        x = self.input_layernorm(x)
        x = x.reshape(-1, self.merged_dim)               # (seq_len/4, 5120)
        x = nn.gelu(self.mm_input_projection(x))
        x = self.mm_output_projection(x)                  # (seq_len/4, text_dim)
        return x


# ================================================================
#  VLM-compatible NemotronH language model
# ================================================================

class VLMNemotronHBackbone(nemotron_h.NemotronHModel):
    """Accepts *either* token ids  or  pre-computed embeddings."""

    def __call__(self, inputs=None, inputs_embeds=None, cache=None):
        if inputs_embeds is not None:
            hidden = inputs_embeds
        else:
            hidden = self.embeddings(inputs)

        if cache is None:
            cache = [None] * len(self.layers)
        attn_mask = create_attention_mask(hidden, cache[self.fa_idx])
        ssm_mask = create_ssm_mask(hidden, cache[self.ssm_idx])

        cc = 0
        for layer in self.layers:
            if layer.block_type in ("M", "*"):
                c = cache[cc]; cc += 1
            else:
                c = None
            mask = attn_mask if layer.block_type == "*" else ssm_mask
            hidden = layer(hidden, mask=mask, cache=c)

        return self.norm_f(hidden)


class VLMLanguageModel(nn.Module):
    def __init__(self, args: nemotron_h.ModelArgs):
        super().__init__()
        self.args = args
        self.backbone = VLMNemotronHBackbone(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.model_type = args.model_type

    def __call__(self, inputs=None, inputs_embeds=None, cache=None):
        out = self.backbone(inputs=inputs, inputs_embeds=inputs_embeds, cache=cache)
        return self.lm_head(out)

    @property
    def layers(self):
        return self.backbone.layers

    def make_cache(self):
        caches = []
        for l in self.layers:
            if l.block_type == "M":
                caches.append(MambaCache())
            elif l.block_type == "*":
                caches.append(KVCache())
        return caches


# ================================================================
#  Full VLM wrapper
# ================================================================

class SarvamVLM(nn.Module):
    def __init__(self, vision_cfg: dict, llm_cfg: nemotron_h.ModelArgs,
                 spatial_merge_size: int = 2):
        super().__init__()
        self.vision_tower = VisionEncoder(vision_cfg)
        self.vision_projection = SarvamVisionProjection(
            vision_dim=vision_cfg["hidden_size"],
            text_dim=llm_cfg.hidden_size,
            spatial_merge_size=spatial_merge_size,
        )
        self.language_model = VLMLanguageModel(llm_cfg)

    def get_vision_features(self, pixel_values, grid_thw):
        """Vision tower → projection → reorder."""
        h, window_index = self.vision_tower(pixel_values, grid_thw)
        h = self.vision_projection(h)  # (n_merged, text_dim)
        # undo window reorder
        rev = mx.argsort(window_index, axis=0)
        h = h[rev, :]
        return h

    def embed_tokens(self, input_ids):
        return self.language_model.backbone.embeddings(input_ids)


# ================================================================
#  Image preprocessing  (replaces Qwen2VLImageProcessor)
# ================================================================

IMAGE_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
IMAGE_STD  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def smart_resize(height: int, width: int, factor: int = 28,
                 min_pixels: int = 3136, max_pixels: int = 1003520):
    """Round (h, w) to multiples of *factor*, staying within pixel budget."""
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h = math.floor(height / beta / factor) * factor
        w = math.floor(width / beta / factor) * factor
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return max(factor, h), max(factor, w)


def preprocess_image(
    image_path: str,
    patch_size: int = 14,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    min_pixels: int = 3136,
    max_pixels: int = 12845056,
):
    """Load an image and return (pixel_values, grid_thw) ready for the encoder.

    pixel_values : mx.array  (n_patches, C·T·pH·pW) = (N, 1176)
    grid_thw     : mx.array  (1, 3)
    """
    img = Image.open(image_path).convert("RGB")

    # Prefer exact HF Qwen2VL preprocessing to avoid patch-order mismatches.
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
            Qwen2VLImageProcessor,
        )

        proc = Qwen2VLImageProcessor(
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            patch_size=patch_size,
            temporal_patch_size=temporal_patch_size,
            merge_size=merge_size,
        )
        out = proc(images=[img], return_tensors="np")
        pixel_values = mx.array(out["pixel_values"])
        grid_thw = mx.array(out["image_grid_thw"], dtype=mx.int32)
        return pixel_values, grid_thw
    except Exception:
        # Fallback to manual path if HF processor is unavailable.
        W, H = img.size
        factor = patch_size * merge_size
        new_h, new_w = smart_resize(H, W, factor, min_pixels, max_pixels)
        img = img.resize((new_w, new_h), Image.BICUBIC)

        arr = np.array(img, dtype=np.float32) / 255.0
        arr = (arr - IMAGE_MEAN) / IMAGE_STD
        arr = arr.transpose(2, 0, 1)
        frames = np.stack([arr, arr], axis=0)

        grid_t = frames.shape[0] // temporal_patch_size
        grid_h = new_h // patch_size
        grid_w = new_w // patch_size
        patches = frames.reshape(
            grid_t,
            temporal_patch_size,
            3,
            grid_h,
            patch_size,
            grid_w,
            patch_size,
        )
        patches = patches.transpose(0, 3, 5, 2, 1, 4, 6)
        patches = patches.reshape(
            -1, 3 * temporal_patch_size * patch_size * patch_size
        )
        pixel_values = mx.array(patches)
        grid_thw = mx.array([[grid_t, grid_h, grid_w]], dtype=mx.int32)
        return pixel_values, grid_thw


# ================================================================
#  Weight loading
# ================================================================

def _sanitize_vision_weights(weights: dict) -> dict:
    """Transpose Conv3d weight from PyTorch→MLX layout."""
    out = {}
    for k, v in weights.items():
        if "position_ids" in k:
            continue
        if "patch_embed.proj.weight" in k:
            # PyTorch (O, I, D, H, W) → MLX (O, D, H, W, I)
            if v.ndim == 5 and v.shape[1] == 3:       # still in PT layout
                v = v.transpose(0, 2, 3, 4, 1)
        out[k] = v
    return out


def _sanitize_llm_weights(weights: dict, args: nemotron_h.ModelArgs) -> dict:
    """conv1d transpose + expert stacking (mirrors nemotron_h.Model.sanitize)."""
    for k in list(weights.keys()):
        if "conv1d.weight" in k and weights[k].shape[-1] != 1:
            weights[k] = weights[k].moveaxis(2, 1)

    for l in range(args.num_hidden_layers):
        prefix = f"backbone.layers.{l}.mixer"
        for m, n in [("down_proj", "fc2"), ("up_proj", "fc1")]:
            first = f"{prefix}.experts.0.{m}.weight"
            if first in weights and args.n_routed_experts:
                to_join = [
                    weights.pop(f"{prefix}.experts.{e}.{m}.weight")
                    for e in range(args.n_routed_experts)
                ]
                weights[f"{prefix}.switch_mlp.{n}.weight"] = mx.stack(to_join)
    return weights


def load_model(model_path: str) -> SarvamVLM:
    path = Path(model_path)

    # ---- configs ----
    with open(path / "config.json") as f:
        main_cfg = json.load(f)
    with open(path / "vision_encoder" / "config.json") as f:
        vis_cfg = json.load(f)
    preproc_cfg = {}
    preproc_file = path / "vision_encoder" / "preprocessor_config.json"
    if preproc_file.exists():
        with open(preproc_file) as f:
            preproc_cfg = json.load(f)

    llm_args = nemotron_h.ModelArgs.from_dict(main_cfg["llm_config"])
    merge_size = vis_cfg.get("spatial_merge_size", 2)

    model = SarvamVLM(vis_cfg, llm_args, spatial_merge_size=merge_size)

    # ---- load & remap weights ----
    all_weights: dict = {}

    # 1) vision encoder
    for f in sorted(glob.glob(str(path / "vision_encoder" / "*.safetensors"))):
        raw = mx.load(f)
        raw = _sanitize_vision_weights(raw)
        for k, v in raw.items():
            all_weights[f"vision_tower.{k}"] = v

    # 2) language model
    for f in sorted(glob.glob(str(path / "language_model" / "*.safetensors"))):
        raw = mx.load(f)
        raw = _sanitize_llm_weights(raw, llm_args)
        for k, v in raw.items():
            all_weights[f"language_model.{k}"] = v

    # 3) vision projection
    proj_file = path / "vision_projection.safetensors"
    if proj_file.exists():
        raw = mx.load(str(proj_file))
        for k, v in raw.items():
            all_weights[f"vision_projection.{k}"] = v
    else:
        print("[WARN] vision_projection.safetensors not found – "
              "projection weights will be random!")

    model.load_weights(list(all_weights.items()), strict=False)
    mx.eval(model.parameters())
    return model, main_cfg, preproc_cfg


# ================================================================
#  Tokenizer helpers
# ================================================================

def load_tokenizer(main_cfg: dict, model_path: str):
    """Try several strategies to load a tokenizer."""
    from transformers import AutoTokenizer

    # 1) try local directory first
    try:
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        print(f"[INFO] Loaded tokenizer from {model_path}")
        return tok
    except Exception:
        pass

    # 2) try the name in config
    name = main_cfg.get("tokenizer_name", "")
    if name:
        try:
            tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
            print(f"[INFO] Loaded tokenizer from HF: {name}")
            return tok
        except Exception:
            pass

    # 3) try language_model subfolder
    lm_path = str(Path(model_path) / "language_model")
    try:
        tok = AutoTokenizer.from_pretrained(lm_path, trust_remote_code=True)
        print(f"[INFO] Loaded tokenizer from {lm_path}")
        return tok
    except Exception:
        pass

    raise RuntimeError(
        "Could not load tokenizer. Please place tokenizer files in the "
        "model directory or ensure the HF tokenizer name in config.json is "
        "accessible."
    )


# ================================================================
#  Generation
# ================================================================

def sample_token(
    logits: mx.array,
    generated_ids: Optional[List[int]] = None,
    temperature: float = 0.2,
    top_p: float = 0.9,
    top_k: int = 40,
    repetition_penalty: float = 1.08,
    repetition_window: int = 256,
    no_repeat_ngram_size: int = 0,
) -> mx.array:
    """Sample a single token from logits (batch=1) with anti-repeat controls."""
    next_logits = np.array(logits[:, -1, :].astype(mx.float32))[0]

    # Penalize recently used tokens to reduce loops in long OCR outputs.
    if (
        generated_ids
        and repetition_penalty > 1.0
        and repetition_window > 0
    ):
        recent = generated_ids[-repetition_window:]
        for tid in set(recent):
            val = next_logits[tid]
            next_logits[tid] = (
                val / repetition_penalty if val > 0 else val * repetition_penalty
            )

    # Hard block exact n-gram continuations to avoid phrase loops.
    if generated_ids and no_repeat_ngram_size and no_repeat_ngram_size > 1:
        n = no_repeat_ngram_size
        if len(generated_ids) >= n - 1:
            prefix = tuple(generated_ids[-(n - 1) :])
            banned = set()
            limit = len(generated_ids) - n + 1
            for i in range(max(0, limit)):
                gram = tuple(generated_ids[i : i + n - 1])
                if gram == prefix:
                    banned.add(generated_ids[i + n - 1])
            if banned:
                next_logits[list(banned)] = -np.inf

    # Greedy decoding path.
    if temperature <= 0.0:
        token = int(np.argmax(next_logits))
        return mx.array([token], dtype=mx.int32)

    # Temperature scaling.
    next_logits = next_logits / max(temperature, 1e-6)

    # Top-k filtering.
    if top_k is not None and top_k > 0 and top_k < next_logits.shape[0]:
        kth = np.argpartition(next_logits, -top_k)[-top_k]
        thresh = next_logits[kth]
        next_logits[next_logits < thresh] = -np.inf

    # Softmax.
    probs = np.exp(next_logits - np.max(next_logits))
    probs_sum = probs.sum()
    if probs_sum <= 0 or not np.isfinite(probs_sum):
        token = int(np.argmax(next_logits))
        return mx.array([token], dtype=mx.int32)
    probs = probs / probs_sum

    # Nucleus filtering.
    if top_p < 1.0:
        order = np.argsort(-probs)
        sorted_probs = probs[order]
        cdf = np.cumsum(sorted_probs)
        keep = cdf <= top_p
        if not np.any(keep):
            keep[0] = True
        first_exceed = np.argmax(cdf > top_p)
        if cdf[first_exceed] > top_p:
            keep[first_exceed] = True
        mask = np.zeros_like(probs, dtype=bool)
        mask[order[keep]] = True
        probs = np.where(mask, probs, 0.0)
        probs_sum = probs.sum()
        if probs_sum > 0:
            probs /= probs_sum
        else:
            probs = np.zeros_like(probs)
            probs[np.argmax(next_logits)] = 1.0

    token = int(np.random.choice(len(probs), p=probs))
    return mx.array([token], dtype=mx.int32)


def generate(
    model: SarvamVLM,
    tokenizer,
    image_path: str,
    prompt: str,
    main_cfg: dict,
    preproc_cfg: dict,
    max_tokens: int = 256,
    temperature: float = 0.2,
    top_p: float = 0.9,
    top_k: int = 40,
    repetition_penalty: float = 1.08,
    repetition_window: int = 256,
    no_repeat_ngram_size: int = 0,
    stop_on_eot: bool = True,
):
    """End-to-end: image + prompt → generated text."""
    vis_cfg = main_cfg.get("vision_config", {})
    patch_size = vis_cfg.get("patch_size", 14)
    temporal_patch_size = vis_cfg.get("temporal_patch_size", 2)
    merge_size = vis_cfg.get("spatial_merge_size", 2)

    image_token_id = main_cfg.get("image_token_id", 8)
    # Use only the real stop token. Token 2 is <bos> for this tokenizer.
    eos_ids = [106] if stop_on_eot else []
    bos_id = main_cfg.get("bos_token_id", 1)

    min_pixels = int(preproc_cfg.get("min_pixels", 3136))
    max_pixels = int(preproc_cfg.get("max_pixels", 12845056))
    print(f"[INFO] Preprocessor pixels: min={min_pixels}, max={max_pixels}")

    # ---- image processing ----
    print(f"[INFO] Processing image: {image_path}")
    pixel_values, grid_thw = preprocess_image(
        image_path, patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        merge_size=merge_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    n_vis_tokens = int(grid_thw[0, 0].item()
                       * (grid_thw[0, 1].item() // merge_size)
                       * (grid_thw[0, 2].item() // merge_size))
    print(f"[INFO] Grid (t,h,w) = {grid_thw[0].tolist()}, "
          f"vision tokens after projection = {n_vis_tokens}")

    # ---- build input_ids ----
    image_start_tok = main_cfg.get("image_start_token", "<start_of_image>")
    image_end_tok = main_cfg.get("image_end_token", "<end_of_image>")
    image_soft_tok = main_cfg.get("image_token", "<image_soft_token>")

    # Gemma-style chat template with vision tokens
    image_placeholder = image_soft_tok * n_vis_tokens
    full_prompt = (
        f"<start_of_turn>user\n"
        f"{image_start_tok}{image_placeholder}{image_end_tok}\n"
        f"{prompt}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )

    # Tokenize (add_special_tokens=True prepends <bos>)
    encoded = tokenizer.encode(full_prompt, add_special_tokens=True)
    input_ids = mx.array([encoded])
    print(f"[INFO] Input sequence length = {input_ids.shape[1]} "
          f"(including {n_vis_tokens} image placeholders)")
    print(f"[DEBUG] First 10 tokens: {encoded[:10]}")
    print(f"[DEBUG] Last  10 tokens: {encoded[-10:]}")

    # ---- vision features ----
    print("[INFO] Running vision encoder + projection ...")
    t0 = time.time()
    vision_features = model.get_vision_features(pixel_values, grid_thw)
    mx.eval(vision_features)
    print(f"[INFO] Vision done in {time.time()-t0:.2f}s, "
          f"features shape = {vision_features.shape}")

    # ---- merge embeddings ----
    text_embeds = model.embed_tokens(input_ids)             # (1, seq, dim)

    # find image-token positions via numpy
    ids_np = np.array(input_ids[0])
    img_positions = np.where(ids_np == image_token_id)[0]

    if len(img_positions) != n_vis_tokens:
        print(f"[WARN] Expected {n_vis_tokens} image tokens but found "
              f"{len(img_positions)} in input_ids. "
              "Token merging may be incorrect.")

    # Replace embeddings at image-token positions with vision features
    n_replace = min(len(img_positions), vision_features.shape[0])
    if n_replace > 0:
        # Use MLX scatter: build index array and put_along_axis
        # Simpler approach: construct replacement row by row
        seq_len = text_embeds.shape[1]
        dim = text_embeds.shape[2]
        vis = vision_features.astype(text_embeds.dtype)

        # Create a (seq_len, dim) mask: 1 where image token, 0 elsewhere
        is_img = mx.array(ids_np == image_token_id, dtype=text_embeds.dtype)  # (seq,)
        is_img = is_img[None, :, None]  # (1, seq, 1)

        # Build a full-sequence vision tensor aligned to img positions
        # Fill a (1, seq_len, dim) tensor with vision features at the right spots
        vis_full = mx.zeros_like(text_embeds)
        # place vision features at consecutive image positions
        vis_padded = mx.zeros((1, seq_len, dim), dtype=text_embeds.dtype)
        for i in range(n_replace):
            pos = int(img_positions[i])
            vis_padded = vis_padded.at[0, pos, :].add(vis[i])

        merged = text_embeds * (1 - is_img) + vis_padded * is_img
    else:
        merged = text_embeds

    # ---- prefill ----
    print("[INFO] Running prefill ...")
    t0 = time.time()
    cache = model.language_model.make_cache()
    logits = model.language_model(inputs_embeds=merged, cache=cache)
    mx.eval(logits)
    print(f"[INFO] Prefill done in {time.time()-t0:.2f}s")

    # ---- autoregressive generation ----
    print("[INFO] Generating (streaming) ...")
    t0 = time.time()
    prefill_end = t0
    tokens_out: list = []
    next_tok = sample_token(
        logits,
        generated_ids=tokens_out,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        repetition_window=repetition_window,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )
    mx.eval(next_tok)
    first_id = int(next_tok.item())
    tokens_out.append(first_id)
    first_token_at = time.time()
    print(f"[DEBUG] First token: id={first_id}, "
          f"decoded={tokenizer.decode([first_id])!r}")

    # Stream only the newly decoded suffix each step.
    printed_text = ""

    def stream_new_text():
        nonlocal printed_text
        current_text = tokenizer.decode(
            tokens_out,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if current_text.startswith(printed_text):
            delta = current_text[len(printed_text) :]
        else:
            # Rare fallback when tokenizer decode normalization differs.
            delta = current_text
            if printed_text:
                print("\n[WARN] Stream resynced.", flush=True)
        if delta:
            print(delta, end="", flush=True)
        printed_text = current_text

    stream_new_text()

    for step in range(max_tokens - 1):
        if eos_ids and tokens_out[-1] in eos_ids:
            break
        inp = mx.array([[tokens_out[-1]]])
        logits = model.language_model(inputs=inp, cache=cache)
        next_tok = sample_token(
            logits,
            generated_ids=tokens_out,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            repetition_window=repetition_window,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        mx.eval(next_tok)
        tokens_out.append(int(next_tok.item()))

        stream_new_text()

    elapsed = time.time() - t0
    generation_elapsed = max(1e-9, elapsed)
    ttft = max(0.0, first_token_at - prefill_end)
    # trim eos
    for eid in eos_ids:
        if eid in tokens_out:
            tokens_out = tokens_out[:tokens_out.index(eid)]

    text = tokenizer.decode(tokens_out, skip_special_tokens=True)
    tps = len(tokens_out) / generation_elapsed
    print(f"\n\n{'='*60}")
    print(f"Generated {len(tokens_out)} tokens in {generation_elapsed:.2f}s")
    print(f"Time to first token: {ttft:.2f}s")
    print(f"Generation throughput: {tps:.1f} tok/s")
    print(f"{'='*60}")
    print(text)
    return text


# ================================================================
#  Main
# ================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Sarvam VLM inference (MLX, self-contained)")
    parser.add_argument("--model", type=str,
                        default="/Users/rachittibrewal/Documents/mlx/"
                                "mlx-lm/final-ckpt-reorganized",
                        help="Path to reorganized checkpoint")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to input image")
    parser.add_argument("--prompt", type=str,
                        default="Describe this image in detail.",
                        help="Text prompt")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.2,
                        help="Sampling temperature; 0 = greedy")
    parser.add_argument("--top-p", type=float, default=0.9,
                        help="Nucleus sampling threshold")
    parser.add_argument("--top-k", type=int, default=40,
                        help="Top-k sampling cutoff")
    parser.add_argument("--repetition-penalty", type=float, default=1.08,
                        help="Penalty >1 discourages token repetition")
    parser.add_argument("--repetition-window", type=int, default=256,
                        help="How many recent tokens to penalize")
    parser.add_argument("--no-repeat-ngram-size", type=int, default=8,
                        help="Block repeated n-gram continuations (0 disables)")
    parser.add_argument(
        "--no-stop-on-eot",
        action="store_true",
        help="Do not stop when <end_of_turn> is generated.",
    )
    args = parser.parse_args()

    print(f"[INFO] Loading model from {args.model} ...")
    t0 = time.time()
    model, main_cfg, preproc_cfg = load_model(args.model)
    print(f"[INFO] Model loaded in {time.time()-t0:.2f}s")

    tokenizer = load_tokenizer(main_cfg, args.model)

    generate(
        model,
        tokenizer,
        args.image,
        args.prompt,
        main_cfg,
        preproc_cfg,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        repetition_window=args.repetition_window,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        stop_on_eot=not args.no_stop_on_eot,
    )


if __name__ == "__main__":
    main()
