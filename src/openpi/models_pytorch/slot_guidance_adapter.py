import torch
from torch import nn
import torch.nn.functional as F  # noqa: N812


class SlotChangeProjector(nn.Module):
    """Project history slots and predicted slot changes into condition tokens."""

    def __init__(
        self,
        *,
        slot_dim: int = 256,
        cond_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.cond_dim = int(cond_dim)
        self.net = nn.Sequential(
            nn.Linear(self.slot_dim * 3, self.cond_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.cond_dim, self.cond_dim),
            nn.LayerNorm(self.cond_dim),
        )

    def forward(self, slot_z: torch.Tensor, slot_delta: torch.Tensor) -> torch.Tensor:
        if slot_z.ndim != 3 or slot_delta.ndim != 3:
            raise ValueError(
                f"slot_z and slot_delta must be [B,K,D], got {slot_z.shape=} {slot_delta.shape=}"
            )
        if slot_z.shape != slot_delta.shape:
            raise ValueError(f"slot_z and slot_delta shapes must match, got {slot_z.shape} and {slot_delta.shape}")
        if slot_z.shape[-1] != self.slot_dim:
            raise ValueError(f"slot feature dim {slot_z.shape[-1]} does not match configured slot_dim {self.slot_dim}")

        x = torch.cat([slot_z, slot_delta, slot_z + slot_delta], dim=-1)
        return self.net(x)


class SlotCrossAttentionAdapter(nn.Module):
    """Cross-attention adapter that lets hidden states read slot-change tokens."""

    def __init__(
        self,
        *,
        d_model: int,
        cond_dim: int = 256,
        num_heads: int = 4,
        bottleneck_dim: int = 128,
        dropout: float = 0.0,
        gate_init: float = 0.0,
        zero_init_up: bool = True,
    ) -> None:
        super().__init__()
        self.h_norm = nn.LayerNorm(d_model)
        self.g_norm = nn.LayerNorm(cond_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=int(num_heads),
            dropout=float(dropout),
            kdim=cond_dim,
            vdim=cond_dim,
            batch_first=True,
        )
        self.down = nn.Linear(d_model, int(bottleneck_dim))
        self.up = nn.Linear(int(bottleneck_dim), d_model)
        self.dropout = nn.Dropout(float(dropout))
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

        if zero_init_up:
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        condition_tokens: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if condition_tokens is None:
            return hidden_states
        if condition_tokens.ndim != 3:
            raise ValueError(f"condition_tokens must be [B,K,D], got {condition_tokens.shape}")

        adapter_dtype = self.down.weight.dtype
        query = self.h_norm(hidden_states.to(dtype=adapter_dtype))
        key_value = self.g_norm(condition_tokens.to(dtype=adapter_dtype))
        attended, _ = self.cross_attn(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        update = self.up(self.dropout(F.gelu(self.down(attended))))
        return hidden_states + self.gate.to(dtype=hidden_states.dtype) * update.to(dtype=hidden_states.dtype)
