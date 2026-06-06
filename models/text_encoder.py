import torch
import torch.nn as nn


class TextEncoder(nn.Module):
    """
    Wraps the CLIP transformer text branch.

    Accepts soft prompts produced by :class:`PromptLearner` and returns
    per-class text feature vectors (shape ``[n_cls, embed_dim]``).
    """

    def __init__(self, clip_model: nn.Module) -> None:
        super().__init__()
        self.transformer         = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final            = clip_model.ln_final
        self.text_projection     = clip_model.text_projection
        self.dtype               = clip_model.dtype

    def forward(
        self,
        prompts: torch.Tensor,           # (n_cls, seq_len, ctx_dim)
        tokenized_prompts: torch.Tensor, # (n_cls, seq_len)
    ) -> torch.Tensor:
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)          # (seq_len, n_cls, ctx_dim)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)          # (n_cls, seq_len, ctx_dim)
        x = self.ln_final(x).type(self.dtype)
        # Take features at [EOS] token position
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)]
        x = x @ self.text_projection
        return x                         # (n_cls, embed_dim)
