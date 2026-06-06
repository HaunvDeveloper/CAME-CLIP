from typing import List

import torch
import torch.nn as nn
import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

_tokenizer = _Tokenizer()


class PromptLearner(nn.Module):
    """
    Learnable context vectors prepended to each class token embedding.

    Implements CoCoOp-style soft prompt learning: a shared context vector
    ``ctx`` of shape ``(n_ctx, ctx_dim)`` is concatenated with the fixed
    prefix ([SOS]) and suffix (class name + [EOS]) embeddings.
    """

    def __init__(
        self,
        class_names: List[str],
        clip_model: nn.Module,
        n_ctx: int = 16,
        ctx_init: str = '',
    ) -> None:
        super().__init__()

        n_cls   = len(class_names)
        dtype   = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]

        if ctx_init:
            ctx_init = ctx_init.replace('_', ' ')
            n_ctx    = len(ctx_init.split())
            prompt   = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors   = embedding[0, 1:1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            ctx_vectors   = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = ' '.join(['X'] * n_ctx)

        print(f'[PromptLearner] Initial context: "{prompt_prefix}"')
        self.ctx = nn.Parameter(ctx_vectors)   # learnable

        prompts           = [f'{prompt_prefix} {name}.' for name in class_names]
        tokenized_prompts = torch.cat([clip.tokenize(p, truncate=True) for p in prompts])

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        # Fixed parts — stored as buffers (not learnable, but moved with .to(device))
        self.register_buffer('token_prefix', embedding[:, :1, :])          # [SOS]
        self.register_buffer('token_suffix', embedding[:, 1 + n_ctx:, :])  # class + [EOS]

        self.n_cls             = n_cls
        self.n_ctx             = n_ctx
        self.tokenized_prompts = tokenized_prompts   # (n_cls, seq_len)
        self.class_names       = class_names

    def forward(self) -> torch.Tensor:
        ctx = self.ctx  # (n_ctx, ctx_dim)
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        # (n_cls, seq_len, ctx_dim)
        return torch.cat([self.token_prefix, ctx, self.token_suffix], dim=1)
