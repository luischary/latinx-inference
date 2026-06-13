import math
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange
import numpy as np


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        # div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(max_len)))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        return x + self.pe[: x.size(0)]


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class IdentityBlock(nn.Module):
    """
    Bloco para ser utilizado no caso de skip connections
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, bias=False, groups=8, normalize=True):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels, out_channels, 3, 1, 1, bias=bias
        )  # nao modifica o tamanho
        if normalize:
            self.norm = nn.GroupNorm(num_groups=groups, num_channels=in_channels)
        else:
            self.norm = None
        self.activation = nn.SiLU()

    def forward(self, x):
        if self.norm is not None:
            x = self.norm(x)
        x = self.activation(x)
        return self.conv(x)


class ResBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        bias=False,
        groups=8,
        normalize=True,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.conv1 = ConvBlock(
            in_channels,
            out_channels,
            bias=bias,
            groups=in_channels // 4,
            normalize=normalize,
        )
        self.conv2 = ConvBlock(
            out_channels,
            out_channels,
            bias=bias,
            groups=out_channels // 4,
            normalize=normalize,
        )
        if out_channels != in_channels:
            self.scale_skip = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.scale_skip = IdentityBlock()

        self.dropout = nn.Dropout(dropout)

    def forward(self, img):
        x = self.conv1(img)
        x = self.dropout(x)
        x = self.conv2(x)

        return x + self.scale_skip(img)


class EmbeddingBlock(nn.Module):
    def __init__(
        self,
        channels,
        use_time_embed=True,
        use_cond_embed=True,
        time_embed_dim=128,
        cond_embed_dim=512,
    ):
        super().__init__()

        if use_time_embed:
            self.time_emb_dim = channels * 2
            self.time_projection = nn.Sequential(
                SinusoidalPosEmb(dim=time_embed_dim),
                nn.Linear(time_embed_dim, time_embed_dim),
                nn.GELU(),
                nn.Linear(time_embed_dim, self.time_emb_dim),
            )
        else:
            self.time_emb_dim = None

        self.use_cond_embed = use_cond_embed
        if use_cond_embed:
            self.embed_dim = channels * 2
            self.cond_projection = nn.Sequential(
                nn.Linear(cond_embed_dim, cond_embed_dim),
                nn.GELU(),
                nn.Linear(cond_embed_dim, self.embed_dim),
            )

    def forward(self, x, cond, time):
        if time is not None and self.time_emb_dim is not None:
            time_emb = self.time_projection(time)
            time_emb = rearrange(time_emb, "b c -> b c 1 1")
            scale, shift = torch.chunk(time_emb, 2, dim=1)
            x = x * (scale + 1) + shift
        if self.use_cond_embed:
            cond_emb = self.cond_projection(cond)
            cond_emb = rearrange(cond_emb, "b c -> b c 1 1")
            scale, shift = torch.chunk(cond_emb, 2, dim=1)
            x = x * (scale + 1) + shift

        return x


class Upsampler(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Conv2d(in_channels, out_channels, 3, 1, 1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class Downsampler(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsampler = nn.Conv2d(in_channels, out_channels, 4, 2, 1)

    def forward(self, x):
        return self.downsampler(x)


class ContractingStep(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        n_blocks,
        self_attention=False,
        attention_heads=64,
        use_cond_embed=True,
        cond_embed_dim: int = 1024,
    ):
        super().__init__()

        self.down = Downsampler(in_channels, out_channels)
        if use_cond_embed:
            self.embed_block = EmbeddingBlock(
                channels=out_channels, cond_embed_dim=cond_embed_dim
            )
        else:
            self.embed_block = None

        self.blocks = torch.nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(
                ResBlock(
                    in_channels=out_channels,
                    out_channels=out_channels,
                )
            )
        if self_attention:
            self.self_attention = NewAttentionBlock(
                n_heads=attention_heads,
                n_channels=out_channels,
                use_cross_attention=False,
            )
        else:
            self.self_attention = None

    def forward(self, x, cond=None, time=None):
        x = self.down(x)

        if self.embed_block is not None:
            x = self.embed_block(x, cond, time)

        for module in self.blocks:
            x = module(x)

        if self.self_attention is not None:
            x = self.self_attention(x)

        return x


class ExpansiveStep(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        n_blocks,
        self_attention=False,
        attention_heads=64,
        use_cond_embed=True,
        cond_embed_dim: int = 1024,
    ):
        super().__init__()

        if use_cond_embed:
            self.embedding_block = EmbeddingBlock(
                channels=in_channels, cond_embed_dim=cond_embed_dim
            )
        else:
            self.embedding_block = None

        self.blocks = torch.nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(
                ResBlock(
                    in_channels=in_channels,
                    out_channels=in_channels,
                )
            )
        if self_attention:
            self.self_attention = AttentionBlock(
                n_heads=attention_heads, n_channels=in_channels
            )
        else:
            self.self_attention = None

        self.up = Upsampler(in_channels, out_channels)

    def forward(self, x, cond=None, time=None):
        if self.embedding_block is not None:
            x = self.embedding_block(x, cond, time)

        for block in self.blocks:
            x = block(x)

        if self.self_attention is not None:
            x = self.self_attention(x)

        return self.up(x)


class AttentionBlock(nn.Module):
    def __init__(self, n_heads, n_channels, head_dim=32):
        super().__init__()

        self.n_channels = n_channels
        self.n_heads = n_heads
        self.hidden_dim = 2 * n_channels
        self.norm = nn.GroupNorm(n_heads, num_channels=n_channels)
        self.project_qkv = nn.Conv1d(n_channels, self.hidden_dim * 3, 1)
        self.attention = QKVAttention()
        self.project_out = nn.Conv1d(self.hidden_dim, n_channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.reshape(b, c, -1)
        qkv = self.project_qkv(self.norm(x))
        qkv = qkv.reshape(b * self.n_heads, -1, qkv.shape[2])
        y = self.attention(qkv).reshape((b, self.hidden_dim, -1))
        y = self.project_out(y)
        return (y + x).reshape(b, c, h, w)


class QKVAttention(nn.Module):
    def forward(self, qkv):
        # breaks into q k v
        channels = qkv.shape[1] // 3
        q, k, v = torch.split(qkv, channels, dim=1)
        scale = 1 / math.sqrt(math.sqrt(channels))
        weight = torch.einsum("bct, bds -> bts", q * scale, k * scale)
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        return torch.einsum("bts, bcs -> bct", weight, v)


class MultiHeadedSelfAttention(nn.Module):
    def __init__(self, num_heads: int = 12, embed_dim: int = 768, head_dim: int = None):
        super().__init__()

        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.head_dim = head_dim
        if num_heads is not None:
            assert (
                embed_dim % num_heads == 0
            ), "The number of dimensions must be divible by the number of heads"
            self.head_dim = embed_dim // num_heads
        elif head_dim is not None:
            assert (
                embed_dim % head_dim == 0
            ), "The number of dimensions per head must be a multiple of embed_dim"
            self.num_heads = embed_dim // head_dim
        else:
            raise NotImplementedError(
                "num_heads or head_dim must not be None to calculate MultiHeadSelfAttention"
            )

        self.out_projection = nn.Linear(self.head_dim * self.num_heads, self.embed_dim)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: torch.Tensor = None,
    ):
        b, _, _, _ = q.shape
        k_t = torch.transpose(k, -1, -2)
        # shapes for q, k, v are [B, heads, SEQ, HEAD_DIM]
        # for K_t we have [B,  heads, HEAD_DIM, SEQ]
        qk = torch.einsum("bhsd, bhde -> bhse", q, k_t)
        # shape of qk is [B, heads, SEQ, SEQ]
        # apply the mask
        if attention_mask is not None:
            masked_attention = qk.masked_fill(attention_mask == 0, float("-inf"))
        else:
            masked_attention = qk
        attention = torch.softmax(masked_attention / np.sqrt(self.embed_dim), dim=-1)
        # [batch, head, decoder_len, head_dim] * [batch, head, encoder_len, head_dim]
        full_attention = torch.einsum("bhde, bher -> bhdr", attention, v)
        # transforma de [b, heads, seq, dim] para [b, seq, heads, dim]
        # concatenate all heads returning to the original shape
        final_attention = full_attention.transpose(1, 2).reshape(
            (b, -1, self.head_dim * self.num_heads)
        )

        return self.out_projection(final_attention)


class SelfAttention(nn.Module):
    def __init__(self, embed_dim, n_heads: int = None, head_dim: int = None):
        super().__init__()

        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = head_dim
        if n_heads is not None:
            assert (
                embed_dim % n_heads == 0
            ), "embed_dim must be divisible by n_heads to perform multihead attention"
            self.head_dim = embed_dim // n_heads
        elif head_dim is not None:
            assert (
                embed_dim % head_dim == 0
            ), "embed_dim must be divisible by head_dim to performe multihead attention"
            self.n_heads = embed_dim // head_dim
        else:
            raise NotImplementedError("n_heads or head_dim must not be None")

        self.project_q = nn.Linear(embed_dim, self.n_heads * self.head_dim)
        self.project_k = nn.Linear(embed_dim, self.n_heads * self.head_dim)
        self.project_v = nn.Linear(embed_dim, self.n_heads * self.head_dim)

        self.attention = MultiHeadedSelfAttention(
            num_heads=self.n_heads, embed_dim=self.embed_dim
        )

    def forward(self, x):
        b, seq, dim = x.shape
        q = (
            self.project_q(x)
            .reshape(b, seq, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        # b, heads, length, embed
        k = (
            self.project_k(x)
            .reshape(b, seq, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        # b, heads, length, embed
        v = (
            self.project_v(x)
            .reshape(b, seq, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        # b, heads, length, embed
        attention_applied = self.attention(q, k, v)

        return attention_applied


class CrossAttention(nn.Module):
    """
    CrossAttention para o condicionamento da rede.
    A querie eh gerada com base na imagem atual e keys e values nas features de
    condicionamento.
    """

    def __init__(
        self, embed_dim, n_heads: int = None, head_dim: int = None, cond_dim: int = 1024
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.head_dim = head_dim
        self.n_heads = n_heads
        if n_heads is not None:
            self.n_heads = n_heads
            assert (
                embed_dim % n_heads == 0
            ), "embed_dim must be divisible by n_heads to perform multihead attention"
            self.head_dim = embed_dim // n_heads
        elif head_dim is not None:
            assert (
                embed_dim % head_dim == 0
            ), "embed_dim must be divisible by head_dim to performe multihead attention"
            self.n_heads = embed_dim // head_dim
        else:
            raise NotImplementedError("n_heads or head_dim must not be None")

        self.project_q = nn.Linear(embed_dim, self.n_heads * self.head_dim)
        self.project_k = nn.Linear(cond_dim, self.n_heads * self.head_dim)
        self.project_v = nn.Linear(cond_dim, self.n_heads * self.head_dim)

        self.attention = MultiHeadedSelfAttention(
            num_heads=self.n_heads, embed_dim=self.embed_dim, head_dim=self.head_dim
        )

    def forward(self, x, cond):
        b, seq, dim = x.shape
        q = (
            self.project_q(x)
            .reshape(b, seq, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        # b, heads, embed, length
        k = self.project_k(cond).reshape(b, self.n_heads, 1, self.head_dim)
        # b, heads, length, embed
        v = self.project_v(cond).reshape(b, self.n_heads, 1, self.head_dim)
        # b, heads, length, embed
        attention_applied = self.attention(q, k, v)

        return attention_applied


class NewAttentionBlock(nn.Module):
    def __init__(
        self,
        n_channels,
        n_heads=None,
        head_dim=None,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.n_heads = n_heads

        # normalizacao usando group norm para se comportar como um layernorm
        self.norm_pre = nn.LayerNorm(n_channels)
        self.norm_self = nn.LayerNorm(n_channels)
        self.norm_mlp = nn.LayerNorm(n_channels)

        self.self_attention = SelfAttention(
            embed_dim=n_channels, n_heads=n_heads, head_dim=head_dim
        )

        self.mlp_self = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(n_channels, 4 * n_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * n_channels, n_channels),
        )

    def forward(self, x):
        """
        Uso bastante transpose nas normalizacoes para poder usar o group norm no lugar do layernorm pois
        eh muito dificil apontar os tamanhos todos que precisa na criacao do layernorm, enquanto no group
        norm so precisamos da quantidade de canais
        """
        # for the hole block we will use a different shape [b, lenght, dim]
        (
            b,
            c,
            h,
            w,
        ) = x.shape
        x = x.reshape((b, c, -1)).transpose(1, 2)
        x_norm = self.norm_pre(x)
        # new shape = [b, lenght, dim (n_channels)]
        x_self = self.self_attention(x_norm)
        x_self = self.norm_self((x_self + x_norm))

        x_self_mlp = self.mlp_self(x_self)
        x_att = self.norm_mlp((x_self_mlp + x_self))

        # volta para o shape original
        x_att = x_att.transpose(2, 1).reshape((b, c, h, w))
        return x_att


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


class NewContractingStep(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        n_blocks,
        self_attention=False,
        cross_attention=False,
        attention_heads=None,
        head_dim=None,
        use_time_cond_embed=True,
        time_embed_dim=128,
        use_cond_embed=False,
        cond_embed_dim: int = 1024,
    ):
        super().__init__()

        self.use_cross_attention = cross_attention
        self.use_cond_embed = use_cond_embed
        self.use_time_cond_embed = use_time_cond_embed

        self.down = Downsampler(in_channels, out_channels)

        self.blocks = torch.nn.ModuleList()
        # cada bloco vai ser RESNET + TIME EMBEDDING + RESNET
        for _ in range(n_blocks):
            subblock = torch.nn.ModuleList()
            subblock.append(
                ResBlock(
                    in_channels=out_channels,
                    out_channels=out_channels,
                )
            )
            if use_cond_embed or use_time_cond_embed:
                subblock.append(
                    EmbeddingBlock(
                        channels=out_channels,
                        cond_embed_dim=cond_embed_dim,
                        use_time_embed=use_time_cond_embed,
                        time_embed_dim=time_embed_dim,
                        use_cond_embed=use_cond_embed,
                    )
                )
            subblock.append(
                ResBlock(
                    in_channels=out_channels,
                    out_channels=out_channels,
                )
            )
            self.blocks.append(subblock)

        if self_attention:
            self.self_attention = NewAttentionBlock(
                n_heads=attention_heads,
                head_dim=head_dim,
                n_channels=out_channels,
                use_cross_attention=cross_attention,
                cross_att_dim=cond_embed_dim,
            )
        else:
            self.self_attention = None

    def forward(self, x, cond=None, time=None):
        x = self.down(x)

        if self.self_attention is not None:
            if self.use_cross_attention:
                x = self.self_attention(x, cond)
            else:
                x = self.self_attention(x)

        for block in self.blocks:
            if self.use_time_cond_embed or self.use_cond_embed:
                x = block[0](x)  # res1
                x = block[1](x, cond, time)  # time injection
                x = block[2](x)  # res2
            else:
                for subblock in block:
                    x = subblock(x)

        return x


class NewExpansiveStep(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        n_blocks,
        self_attention=False,
        cross_attention=False,
        attention_heads=None,
        head_dim=None,
        use_time_cond_embed=True,
        time_embed_dim=128,
        use_cond_embed=False,
        cond_embed_dim: int = 1024,
    ):
        super().__init__()

        self.use_cross_attention = cross_attention
        self.use_cond_embed = use_cond_embed
        self.use_time_cond_embed = use_time_cond_embed

        self.blocks = torch.nn.ModuleList()
        # cada bloco vai ser RESNET + TIME EMBEDDING + RESNET
        for _ in range(n_blocks):
            subblock = torch.nn.ModuleList()
            subblock.append(
                ResBlock(
                    in_channels=in_channels,
                    out_channels=in_channels,
                )
            )
            if use_cond_embed or use_time_cond_embed:
                subblock.append(
                    EmbeddingBlock(
                        channels=in_channels,
                        cond_embed_dim=cond_embed_dim,
                        use_time_embed=use_time_cond_embed,
                        time_embed_dim=time_embed_dim,
                        use_cond_embed=use_cond_embed,
                    )
                )
            subblock.append(
                ResBlock(
                    in_channels=in_channels,
                    out_channels=in_channels,
                )
            )
            self.blocks.append(subblock)

        if self_attention:
            self.self_attention = NewAttentionBlock(
                n_heads=attention_heads,
                head_dim=head_dim,
                n_channels=in_channels,
                use_cross_attention=cross_attention,
                cross_att_dim=cond_embed_dim,
            )
        else:
            self.self_attention = None

        self.up = Upsampler(in_channels, out_channels)

    def forward(self, x, cond=None, time=None):
        if self.self_attention is not None:
            if self.use_cross_attention:
                x = self.self_attention(x, cond)
            else:
                x = self.self_attention(x)

        for block in self.blocks:
            if self.use_time_cond_embed or self.use_cond_embed:
                x = block[0](x)  # res1
                x = block[1](x, cond, time)  # time injection
                x = block[2](x)  # res2
            else:
                for subblock in block:
                    x = subblock(x)

        return self.up(x)
