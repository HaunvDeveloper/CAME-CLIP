from typing import List, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .text_encoder import TextEncoder
from .prompt_learner import PromptLearner
from .visual_modules import (
    CrossTemporalTransformerMean,
    TemporalTransformerMean,
    GatedFusion,
)


class Direct_Motion_TriStream_Text_Model(nn.Module):
    """
    Tri-stream engagement recognition model.

    Three streams
    -------------
    1. **Context stream** — cross-temporal attention between face and
       full-frame CLIP features.
    2. **Motion stream** — temporal transformer over frame-difference
       magnitudes projected into feature space.
    3. **Text stream** — learnable soft prompt + frozen CLIP text encoder
       producing per-class text anchors for contrastive classification.

    The context and motion streams are fused with a gated mechanism and
    matched against text features via a learnable temperature logit scale.
    """

    def __init__(
        self,
        clip_model: nn.Module,
        class_descriptors: List[str],
        hidden_dim: int = 512,
        num_segments: int = 16,
        n_ctx: int = 16,
        ctx_init: str = '',
    ) -> None:
        super().__init__()
        self.hidden_dim   = hidden_dim
        self.num_segments = num_segments
        n_cls = len(class_descriptors)

        # ── 1. Frozen CLIP visual backbone ─────────────────────────────────
        self.image_encoder = clip_model.visual
        for param in self.image_encoder.parameters():
            param.requires_grad = False

        # ── 2. Text branch ─────────────────────────────────────────────────
        self.prompt_learner = PromptLearner(
            class_descriptors, clip_model, n_ctx=n_ctx, ctx_init=ctx_init
        )
        self.text_encoder = TextEncoder(clip_model)

        # ── 3. Visual & motion heads ────────────────────────────────────────
        self.cross_temporal   = CrossTemporalTransformerMean(hidden_dim, max_seq_len=num_segments)
        self.motion_transformer = TemporalTransformerMean(hidden_dim, max_seq_len=num_segments - 1)
        self.gated_fusion     = GatedFusion(hidden_dim)

        # ── 4. Auxiliary classifiers (training-only supervision) ────────────
        self.aux_context = nn.Linear(hidden_dim, n_cls)
        self.aux_motion  = nn.Linear(hidden_dim, n_cls)

        # ── 5. Motion magnitude projection ─────────────────────────────────
        self.motion_proj = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # ── 6. Learnable temperature ────────────────────────────────────────
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    # ------------------------------------------------------------------

    def _extract_visual_features(
        self, face_imgs: torch.Tensor, full_imgs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run frozen CLIP backbone on batched frames."""
        B, T, C, H, W = face_imgs.shape
        with torch.no_grad():
            face_feat = self.image_encoder(face_imgs.view(B * T, C, H, W)).view(B, T, -1).float()
            full_feat = self.image_encoder(full_imgs.view(B * T, C, H, W)).view(B, T, -1).float()
        return face_feat, full_feat

    def forward(
        self,
        face_imgs: torch.Tensor,   # (B, T, C, H, W)
        full_imgs: torch.Tensor,   # (B, T, C, H, W)
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:

        face_feat, full_feat = self._extract_visual_features(face_imgs, full_imgs)

        # Context stream
        f_context = self.cross_temporal(face_feat, full_feat)   # (B, D)

        # Motion stream — L2 norm of consecutive frame differences
        diff         = face_feat[:, 1:] - face_feat[:, :-1]             # (B, T-1, D)
        motion_dist  = torch.norm(diff, p=2, dim=-1, keepdim=True)      # (B, T-1, 1)
        motion_feat  = self.motion_proj(motion_dist)                     # (B, T-1, D)
        f_motion     = self.motion_transformer(motion_feat)              # (B, D)

        # Gated fusion
        visual_features = self.gated_fusion(f_context, f_motion)
        visual_features = visual_features / (visual_features.norm(dim=-1, keepdim=True) + 1e-6)

        # Text features
        prompts           = self.prompt_learner()
        tokenized_prompts = self.prompt_learner.tokenized_prompts
        text_features     = self.text_encoder(prompts, tokenized_prompts)
        text_features     = text_features / (text_features.norm(dim=-1, keepdim=True) + 1e-6)

        logit_scale = self.logit_scale.exp()
        logits      = logit_scale * visual_features @ text_features.t()   # (B, n_cls)

        if return_aux:
            return logits, self.aux_context(f_context), self.aux_motion(f_motion)
        return logits
