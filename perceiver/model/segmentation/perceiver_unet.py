"""Perceiver U-Net: a residual 3D U-Net with a Perceiver IO latent array as global memory.

This is the "Perceiver IO inside a U-Net" design proposed as future work in the 2023 dissertation:

* A convolutional encoder (residual blocks, instance norm) extracts features at 5 scales.
* **Read**: the latent array (N x D) cross-attends to the tokens of one or more encoder scales (each token is a
  voxel's feature vector plus a 3D Fourier position encoding), then a stack of latent self-attention layers
  processes it. Cost is linear in the number of tokens, so high-resolution scales can be read.
* **Write**: at chosen decoder scales every voxel's features (plus position) *query* the latent array and the
  result is added back to the features. Output queries are therefore conditioned on the image (unlike the
  dissertation's learned per-voxel queries); the projection back is zero-initialised so the network starts as a
  plain U-Net and learns how much global context to use.
* A convolutional decoder with skip connections produces logits at several scales (deep supervision).

With ``use_perceiver=False`` the same network is a plain residual U-Net, which is the ablation baseline.
All attention uses ``F.scaled_dot_product_attention`` (fused kernels, no materialised attention matrix).
"""

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from einops import rearrange


@dataclass
class PerceiverUNetConfig:
    in_channels: int = 1
    num_classes: int = 16
    stage_channels: Tuple[int, ...] = (32, 64, 128, 256, 320)
    encoder_blocks: Tuple[int, ...] = (1, 2, 2, 2, 2)
    decoder_blocks: int = 1
    # number of decoder outputs used for deep supervision (full resolution first); 1 = no deep supervision
    deep_supervision_levels: int = 4
    # Perceiver latent memory
    use_perceiver: bool = True
    read_stages: Tuple[int, ...] = (2, 3, 4)
    write_stages: Tuple[int, ...] = (4, 3, 2)
    num_latents: int = 256
    latent_channels: int = 384
    num_latent_layers: int = 6
    num_heads: int = 8
    num_cross_attention_heads: int = 4
    mlp_ratio: int = 4
    num_frequency_bands: int = 8
    dropout: float = 0.0
    drop_path: float = 0.1
    # recompute conv activations in the backward pass (saves memory, ~25% slower)
    gradient_checkpointing: bool = False
    write_query: str = "features"  # "features": voxel features + position; "position": position only

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "PerceiverUNetConfig":
        d = dict(d)
        for k in ("stage_channels", "encoder_blocks", "read_stages", "write_stages"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @property
    def downsampling_factor(self) -> int:
        return 2 ** (len(self.stage_channels) - 1)


# ----------------------------------------------------------------------------------------------------------------
# Convolutional parts
# ----------------------------------------------------------------------------------------------------------------


class ConvNormAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, kernel_size: int = 3, stride: int = 1, act: bool = True):
        super().__init__(
            nn.Conv3d(cin, cout, kernel_size, stride, padding=kernel_size // 2, bias=False),
            nn.InstanceNorm3d(cout, affine=True, eps=1e-5),
            nn.LeakyReLU(0.01, inplace=True) if act else nn.Identity(),
        )


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvNormAct(cin, cout, 3, stride)
        self.conv2 = ConvNormAct(cout, cout, 3, 1, act=False)
        if cin == cout and stride == 1:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.AvgPool3d(stride, stride) if stride > 1 else nn.Identity(),
                nn.Conv3d(cin, cout, 1, bias=False),
                nn.InstanceNorm3d(cout, affine=True, eps=1e-5),
            )
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class Stage(nn.Sequential):
    def __init__(self, cin: int, cout: int, num_blocks: int, stride: int, checkpointing: bool = False):
        blocks = [ResBlock(cin, cout, stride)] + [ResBlock(cout, cout) for _ in range(num_blocks - 1)]
        super().__init__(*blocks)
        self.checkpointing = checkpointing

    def forward(self, x):
        for block in self:
            if self.checkpointing and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x


# ----------------------------------------------------------------------------------------------------------------
# Attention parts
# ----------------------------------------------------------------------------------------------------------------


def fourier_position_encoding(spatial_shape: Sequence[int], num_bands: int, device, dtype=torch.float32) -> torch.Tensor:
    """(prod(spatial_shape), 3 + 6 * num_bands) encoding of patch-relative voxel positions in [-1, 1]."""
    coords = [torch.linspace(-1.0, 1.0, s, device=device, dtype=torch.float32) for s in spatial_shape]
    grid = torch.stack(torch.meshgrid(*coords, indexing="ij"), dim=-1).reshape(-1, len(spatial_shape))
    freqs = (2.0 ** torch.arange(num_bands, device=device, dtype=torch.float32)) * math.pi
    angles = grid[..., None] * freqs  # (L, 3, bands)
    enc = torch.cat([grid, angles.sin().flatten(1), angles.cos().flatten(1)], dim=-1)
    return enc.to(dtype)


def num_position_channels(num_bands: int, ndim: int = 3) -> int:
    return ndim + 2 * ndim * num_bands


class DropPath(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = torch.rand(x.shape[0], *([1] * (x.ndim - 1)), device=x.device) >= self.p
        return x * keep.to(x.dtype) / (1.0 - self.p)


class MLP(nn.Sequential):
    def __init__(self, dim: int, ratio: int, dropout: float = 0.0):
        super().__init__(nn.Linear(dim, dim * ratio), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * ratio, dim))


class Attention(nn.Module):
    """Multi-head attention with separate query / key-value inputs (self-attention when they are the same)."""

    def __init__(self, dim: int, kv_dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} must be divisible by heads {heads}")
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(kv_dim, 2 * dim)
        self.o = nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(self, x_q, x_kv):
        q = rearrange(self.q(x_q), "b n (h c) -> b h n c", h=self.heads)
        k, v = rearrange(self.kv(x_kv), "b n (two h c) -> two b h n c", two=2, h=self.heads)
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.o(rearrange(o, "b h n c -> b n (h c)"))


class LatentSelfAttentionLayer(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int, dropout: float, drop_path: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio, dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.drop_path(self.attn(h, h))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class LatentRead(nn.Module):
    """Latents cross-attend to multi-scale voxel tokens (Perceiver encoder) and are processed by self-attention."""

    def __init__(self, cfg: PerceiverUNetConfig):
        super().__init__()
        d = cfg.latent_channels
        pe = num_position_channels(cfg.num_frequency_bands)
        self.num_bands = cfg.num_frequency_bands
        self.read_stages = tuple(cfg.read_stages)
        self.latents = nn.Parameter(torch.randn(cfg.num_latents, d) * 0.02)
        self.token_proj = nn.ModuleDict(
            {
                str(s): nn.Sequential(nn.LayerNorm(cfg.stage_channels[s] + pe), nn.Linear(cfg.stage_channels[s] + pe, d))
                for s in self.read_stages
            }
        )
        self.scale_embedding = nn.Parameter(torch.zeros(len(self.read_stages), d))
        self.norm_q = nn.LayerNorm(d)
        self.norm_kv = nn.LayerNorm(d)
        self.cross_attn = Attention(d, d, cfg.num_cross_attention_heads, cfg.dropout)
        self.cross_norm = nn.LayerNorm(d)
        self.cross_mlp = MLP(d, cfg.mlp_ratio, cfg.dropout)
        dpr = [cfg.drop_path * i / max(1, cfg.num_latent_layers - 1) for i in range(cfg.num_latent_layers)]
        self.layers = nn.ModuleList(
            [LatentSelfAttentionLayer(d, cfg.num_heads, cfg.mlp_ratio, cfg.dropout, p) for p in dpr]
        )
        self.out_norm = nn.LayerNorm(d)

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        tokens = []
        for i, s in enumerate(self.read_stages):
            f = features[s]
            b = f.shape[0]
            pos = fourier_position_encoding(f.shape[2:], self.num_bands, f.device, f.dtype)
            t = torch.cat([rearrange(f, "b c d h w -> b (d h w) c"), pos.expand(b, -1, -1)], dim=-1)
            tokens.append(self.token_proj[str(s)](t) + self.scale_embedding[i])
        tokens = torch.cat(tokens, dim=1)
        x = self.latents.expand(tokens.shape[0], -1, -1)
        x = x + self.cross_attn(self.norm_q(x), self.norm_kv(tokens))
        x = x + self.cross_mlp(self.cross_norm(x))
        for layer in self.layers:
            x = layer(x)
        return self.out_norm(x)


class LatentWrite(nn.Module):
    """Every voxel of a feature map queries the latent array; the answer is added to its features.

    Queries are built from the voxel's own features and position (input-conditioned Perceiver IO output queries).
    The output projection is zero-initialised, so at initialisation this is the identity.
    """

    def __init__(self, channels: int, cfg: PerceiverUNetConfig):
        super().__init__()
        d = cfg.latent_channels
        pe = num_position_channels(cfg.num_frequency_bands)
        self.num_bands = cfg.num_frequency_bands
        self.use_features = cfg.write_query == "features"
        if cfg.write_query not in ("features", "position"):
            raise ValueError(f"write_query must be 'features' or 'position', got {cfg.write_query!r}")
        q_in = channels + pe if self.use_features else pe
        self.query = nn.Sequential(nn.LayerNorm(q_in), nn.Linear(q_in, d))
        self.attn = Attention(d, d, cfg.num_cross_attention_heads, cfg.dropout)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, channels))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, f: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        b, c, dd, hh, ww = f.shape
        pos = fourier_position_encoding((dd, hh, ww), self.num_bands, f.device, f.dtype)
        if self.use_features:
            q = self.query(torch.cat([rearrange(f, "b c d h w -> b (d h w) c"), pos.expand(b, -1, -1)], dim=-1))
        else:  # ablation: image-independent queries (position only), as the 2023 model's output queries
            q = self.query(pos).expand(b, -1, -1)
        delta = self.out(self.attn(q, latents))
        return f + rearrange(delta, "b (d h w) c -> b c d h w", d=dd, h=hh, w=ww)


# ----------------------------------------------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------------------------------------------


class PerceiverUNet(nn.Module):
    def __init__(self, cfg: PerceiverUNetConfig = PerceiverUNetConfig()):
        super().__init__()
        self.cfg = cfg
        ch = cfg.stage_channels
        n = len(ch)
        if len(cfg.encoder_blocks) != n:
            raise ValueError("encoder_blocks must have one entry per stage")
        if cfg.use_perceiver and (max(cfg.read_stages + cfg.write_stages) >= n or min(cfg.read_stages + cfg.write_stages) < 0):
            raise ValueError("read/write stages out of range")

        ckpt = cfg.gradient_checkpointing
        self.stem = ConvNormAct(cfg.in_channels, ch[0], 3)
        self.encoder = nn.ModuleList(
            [Stage(ch[0], ch[0], cfg.encoder_blocks[0], 1, ckpt)]
            + [Stage(ch[i - 1], ch[i], cfg.encoder_blocks[i], 2, ckpt) for i in range(1, n)]
        )
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, 2, bias=False) for i in range(n - 1)])
        self.decoder = nn.ModuleList([Stage(2 * ch[i], ch[i], cfg.decoder_blocks, 1, ckpt) for i in range(n - 1)])
        n_heads = max(1, min(cfg.deep_supervision_levels, n - 1))
        self.heads = nn.ModuleList([nn.Conv3d(ch[i], cfg.num_classes, 1) for i in range(n_heads)])

        if cfg.use_perceiver:
            self.read = LatentRead(cfg)
            self.write = nn.ModuleDict({str(s): LatentWrite(ch[s], cfg) for s in cfg.write_stages})
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, a=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                if m.weight.abs().sum() == 0:  # keep the zero-initialised write projections
                    continue
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        """Returns a list of logits, full resolution first (length = deep supervision levels while training)."""
        factor = self.cfg.downsampling_factor
        if any(s % factor for s in x.shape[2:]):
            raise ValueError(f"spatial size {tuple(x.shape[2:])} must be divisible by {factor}")

        features = []
        h = self.stem(x)
        for stage in self.encoder:
            h = stage(h)
            features.append(h)

        latents = self.read(features) if self.cfg.use_perceiver else None

        def write(level, f):
            if latents is not None and level in self.cfg.write_stages:
                return self.write[str(level)](f, latents)
            return f

        h = write(len(features) - 1, features[-1])
        outputs = []
        for level in range(len(features) - 2, -1, -1):
            h = self.up[level](h)
            h = self.decoder[level](torch.cat([h, features[level]], dim=1))
            h = write(level, h)
            if level < len(self.heads) and (self.training or level == 0):
                outputs.append(self.heads[level](h))
        return outputs[::-1]

    def parameter_groups(self, weight_decay: float):
        """AdamW groups: no weight decay on norms, biases, latents, embeddings."""
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith("latents") or "embedding" in name:
                no_decay.append(p)
            else:
                decay.append(p)
        return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
