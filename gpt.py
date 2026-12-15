import torch
from torch import nn
from torch.nn import functional as F

from kv_cache import KVCache

class Attention(nn.Module):
    def __init__(self, d_model=768, n_heads=12, n_kv_heads=4):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_q_per_kv = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        self.sqrt_head_dim = self.head_dim ** -0.5
        self.qkv = nn.Linear(d_model, d_model + 2 * n_kv_heads * self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
    def apply_RoPE(self, q: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        B, H, T, D  = q.shape
        q_pairs = q.reshape(B, H, T, D // 2, 2)
        q0 = q_pairs[..., 0]
        q1 = q_pairs[..., 1]
        rot0 = q0 * cos - q1 * sin
        rot1 = q0 * sin + q1 * cos
        return torch.stack((rot0, rot1), dim=-1).reshape(B, H, T, D).to(q.dtype)

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor, layer_idx: int, cache: KVCache | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        qkv: torch.Tensor = self.qkv(x) # [B, T, 768] -> [B, T, 768 + 2 * 256]
        q, k, v = qkv.split([self.d_model, self.d_model // self.n_q_per_kv, self.d_model // self.n_q_per_kv], dim=2)
        q = q.reshape(B, T, self.n_heads, self.head_dim) # [B, T, 768] -> [B, T, 12, 64]
        k = k.reshape(B, T, self.n_kv_heads, self.head_dim) # [B, T, 256] -> [B, T, 4, 64]
        v = v.reshape(B, T, self.n_kv_heads, self.head_dim) # [B, T, 256] -> [B, T, 4, 64]
        q = q.permute(0, 2, 1, 3) # [B, 12, T, 64]
        k = k.permute(0, 2, 1, 3) # [B, 4, T, 64]
        v = v.permute(0, 2, 1, 3) # [B, 4, T, 64]
        # [B, T, H, E] -> [B, H, T, E]
        q = self.apply_RoPE(q, sin, cos)
        k = self.apply_RoPE(k, sin, cos)
        if cache is not None:
            k, v = cache.update(layer_idx, k, v)
        T_total = k.shape[2]
        # qk: torch.Tensor = (q @ k.transpose(-2, -1)) * self.sqrt_head_dim  # [B, 12, T, 64] @ [B, 12, 64, T] -> [B, 12, T, T]
        q = q.reshape(B, self.n_kv_heads, self.n_q_per_kv, T, self.head_dim) # [B, 12, T, 64] -> [B, 4, 3, T, 64]
        k = k.unsqueeze(dim=2)
        qk: torch.Tensor = (q @ k.transpose(-2, -1)) * self.sqrt_head_dim  # [B, 4, 3, T, 64] @ [B, 4, 1, 64, T] -> [B, 4, 3, T, T]
        mask = torch.triu(torch.ones(T, T_total, dtype=torch.bool, device=x.device), diagonal=T_total - T + 1)
        qk = qk.masked_fill(mask, float('-inf'))
        qk = torch.softmax(qk, dim=-1)
        v = v.unsqueeze(dim=2)
        s = qk @ v # [B, 4, 3, T, T] @ [B, 4, 1, T, 64] -> [B, 4, 3, T, 64]
        s = s.permute(0, 3, 1, 2, 4) # [B, 4, 3, T, 64] -> [B, T, 4, 3, 64]
        s = s.reshape(B, T, self.d_model) # [B, T, 4, 3, 64] -> [B, T, 768]
        s = self.out_proj(s) # [B, T, 768] -> [B, T, 768]
        return s

class TransformerBlock(nn.Module):
    def __init__(self, layer_idx: int, d_model=768, n_heads=12, n_kv_heads=4):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn = Attention(d_model, n_heads, n_kv_heads=n_kv_heads)

        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), sin, cos, self.layer_idx, cache)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size=8192,
        d_model=768,
        n_heads=12,
        n_layers=6,
        block_size=256,
        n_kv_heads=4
    ):
        super().__init__()
        head_dim = d_model // n_heads
        assert head_dim % 2 == 0

        inv_freq = 10000.0 ** (
            -torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        )
        positions = torch.arange(block_size, dtype=torch.float32)

        angles = positions[:, None] * inv_freq[None, :]
        
        self.register_buffer("cos_cached", torch.cos(angles), persistent=False)
        self.register_buffer("sin_cached", torch.sin(angles), persistent=False)
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(idx, d_model, n_heads, n_kv_heads=n_kv_heads)
            for idx in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        B, T = x.shape
        assert T <= self.block_size, "Context length exceeded"
        if cache is not None:
            start_pos = cache.seq_len
        else:
            start_pos = 0
        if start_pos + T > self.block_size:
            raise IndexError("Переполнился кв-кеш")
        cos = self.get_buffer("cos_cached")[start_pos:start_pos + T]
        sin = self.get_buffer("sin_cached")[start_pos:start_pos + T]
        tok = self.token_emb(x) # [B, T, 768]
        # pos = self.pos_emb(torch.arange(T, device=idx.device)) # [T, 768]
        # emb = tok + pos
        x = tok
        for block in self.blocks:
            x = block(x, sin, cos, cache)
        if cache is not None:
            cache.advance(T)
        logits = self.lm_head(self.ln_f(x))
        return logits
