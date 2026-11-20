"""LLaVA-OneVision-7B video tokens for the train split (method inputs).

For each sampled frame (384 x 384) this computes, exactly as the official
FastVID / LLaVA-NeXT code does,

* ``token_features`` - the LLM-input video tokens: SigLIP-so400m penultimate-layer
  patch features (27 x 27) -> LLaVA-OneVision projector -> bilinear 2x pooling to
  14 x 14 = 196 tokens of dimension 3584;
* ``salience``       - the [CLS]-probe attention of the pretrained SigLIP head
  (original google/siglip-so400m-patch14-384 post-layernorm + attention-pooling
  head) applied to the same penultimate features, bilinearly pooled to 14 x 14;
* ``frame_features`` - that head's pooled output (1152-d global frame feature).

The whole model runs in float16, as in the paper's evaluation.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "downloads" / "llava-onevision-qwen2-7b-ov-hf"
SIGLIP_DIR = ROOT / "data" / "downloads" / "siglip-so400m-patch14-384"


class VideoEncoder:
    def __init__(self, device: str = "cuda", dtype=torch.float16, model=None):
        from transformers import LlavaOnevisionForConditionalGeneration, SiglipVisionModel

        self.device, self.dtype = device, dtype
        if model is None:
            kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": True, "attn_implementation": "sdpa"}
            try:
                import accelerate  # noqa: F401
                kwargs["device_map"] = {"": device}
                model = LlavaOnevisionForConditionalGeneration.from_pretrained(MODEL_DIR, **kwargs).eval()
            except ImportError:
                model = LlavaOnevisionForConditionalGeneration.from_pretrained(MODEL_DIR, **kwargs).to(device).eval()
        self.model = model
        sig = SiglipVisionModel.from_pretrained(SIGLIP_DIR, torch_dtype=dtype, low_cpu_mem_usage=True)
        self.post_ln = sig.vision_model.post_layernorm.to(device).eval()
        self.head = sig.vision_model.head.to(device).eval()
        del sig

    @torch.no_grad()
    def encode(self, frames: np.ndarray, batch: int = 32) -> dict:
        """frames (T, 384, 384, 3) uint8 -> tokens (T, 196, 3584) fp16, salience (T, 196), global (T, 1152)."""
        toks, sal, glob = [], [], []
        for s in range(0, len(frames), batch):
            x = torch.from_numpy(np.ascontiguousarray(frames[s:s + batch])).to(self.device)
            x = x.permute(0, 3, 1, 2).to(torch.float32).div_(255.0).sub_(0.5).div_(0.5).to(self.dtype)
            hs = self.model.vision_tower(x, output_hidden_states=True).hidden_states[-1]   # (B, 729, 1152)
            # SigLIP head on the penultimate features: [CLS]-probe attention and pooled frame feature.
            h = self.post_ln(hs)
            probe = self.head.probe.repeat(h.shape[0], 1, 1)
            att_out, att_w = self.head.attention(probe, h, h, need_weights=True, average_attn_weights=True)
            pooled = att_out + self.head.mlp(self.head.layernorm(att_out))
            side = int(math.isqrt(hs.shape[1]))
            pooled_side = math.ceil(side / 2)
            w = att_w.reshape(-1, 1, side, side).float()
            w = F.interpolate(w, size=(pooled_side, pooled_side), mode="bilinear").reshape(w.shape[0], -1)
            # Projector, then bilinear 2x pooling (27 x 27 -> 14 x 14), as LLaVA-OneVision does for video.
            feats = self.model.multi_modal_projector(hs)
            dim = feats.shape[-1]
            feats = feats.view(-1, side, side, dim).permute(0, 3, 1, 2)
            feats = F.interpolate(feats, size=(pooled_side, pooled_side), mode="bilinear")
            feats = feats.permute(0, 2, 3, 1).reshape(feats.shape[0], -1, dim)
            toks.append(feats.to(torch.float16).cpu())
            sal.append(w.cpu())
            glob.append(pooled[:, 0].float().cpu())
        return {"token_features": torch.cat(toks).numpy(), "salience": torch.cat(sal).numpy(),
                "frame_features": torch.cat(glob).numpy()}
