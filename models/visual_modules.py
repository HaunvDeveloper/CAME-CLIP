import torch
import torch.nn as nn


class TransformerEncoder(nn.Module):
    """Stack of ``nn.TransformerEncoderLayer`` with a final LayerNorm."""

    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,   # kept for API compatibility; unused (PyTorch infers it)
        mlp_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dim, nhead=heads, dim_feedforward=mlp_dim,
                dropout=dropout, activation='gelu', batch_first=True,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class TemporalTransformerMean(nn.Module):
    """
    Applies a :class:`TransformerEncoder` over a temporal sequence and
    reduces it to a single vector by mean-pooling.

    Input:  ``(B, T, dim)``
    Output: ``(B, dim)``
    """

    def __init__(
        self,
        dim: int,
        depth: int = 3,
        heads: int = 8,
        mlp_dim: int = 2048,
        max_seq_len: int = 16,
    ) -> None:
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, dim))
        self.encoder       = TransformerEncoder(dim, depth, heads, dim // heads, mlp_dim, dropout=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        x = x + self.pos_embedding[:, :T]
        x = self.encoder(x)
        return x.mean(dim=1)   # (B, dim)


class CrossTemporalTransformerMean(nn.Module):
    """
    Fuses face and full-frame temporal sequences via cross-attention.

    Face features attend *to* full-frame features, then the result is
    mean-pooled over time.

    Input:  ``face_seq`` and ``full_seq`` — both ``(B, T, dim)``
    Output: ``(B, dim)``
    """

    def __init__(
        self,
        dim: int,
        depth: int = 2,
        heads: int = 8,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        max_seq_len: int = 16,
    ) -> None:
        super().__init__()
        self.self_face  = TransformerEncoder(dim, depth, heads, dim // heads, mlp_dim, dropout)
        self.self_full  = TransformerEncoder(dim, depth, heads, dim // heads, mlp_dim, dropout)
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
        self.norm       = nn.LayerNorm(dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, dim))

    def forward(self, face_seq: torch.Tensor, full_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = face_seq.shape
        pos = self.pos_embedding[:, :T]

        face = self.self_face(face_seq + pos)
        full = self.self_full(full_seq + pos)

        attn_out, _ = self.cross_attn(query=face, key=full, value=full)
        fused = self.norm(attn_out + face)
        return fused.mean(dim=1)   # (B, dim)


class GatedFusion(nn.Module):
    """
    Element-wise gated fusion of two equal-dimensional feature vectors.

    ``output = gate * f1 + (1 - gate) * f2``
    where ``gate = sigmoid(Linear([f1, f2]))``.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())

    def forward(self, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        g = self.gate(torch.cat([f1, f2], dim=1))
        return g * f1 + (1.0 - g) * f2
