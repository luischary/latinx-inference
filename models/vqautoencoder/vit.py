from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.charymodels.transformer.attention_blocks import RotaryMultiHeadFlashAttention
from src.charymodels.transformer.transformer_blocks import FeedFowardBlock
from src.charymodels.transformer.rotary import precompute_freqs_cis
from models.vqautoencoder.codebook import ProjectionCodebook


@dataclass
class ModelArgs:
    num_layers: int
    embed_dim: int
    hidden_size: int
    num_heads: int
    input_dim: int
    codebook_size: int
    codebook_dim: int
    codebook_beta: int = 0.25
    patch_size: int = 4
    dropout: float = 0.1
    window_size: int = -1
    rotary_theta: int = 10_000

    max_seq_len: int = 3072


class EncoderBlock(nn.Module):
    def __init__(self, params: ModelArgs):
        super().__init__()

        self.attention = RotaryMultiHeadFlashAttention(
            num_heads=params.num_heads,
            embed_dim=params.embed_dim,
            dropout=params.dropout,
            causal=False,
            window_size=params.window_size,
        )
        self.feedforward = FeedFowardBlock(
            embed_dim=params.embed_dim,
            hidden_size=params.hidden_size,
            dropout=params.dropout,
        )

        self.norm_1 = nn.LayerNorm(normalized_shape=params.embed_dim)
        self.norm_2 = nn.LayerNorm(normalized_shape=params.embed_dim)
        self.drop_skip_1 = nn.Dropout(params.dropout)
        self.drop_skip_2 = nn.Dropout(params.dropout)

    def forward(self, x, rotary_freqs):
        x = self.drop_skip_1(x) + self.attention(self.norm_1(x), rotary_freqs)
        x = self.drop_skip_2(x) + self.feedforward(self.norm_2(x))
        return x


class Encoder(nn.Module):
    def __init__(self, params: ModelArgs):
        super().__init__()

        self.patch_size = params.patch_size
        self.input_norm = nn.LayerNorm(normalized_shape=params.input_dim)
        self.rotary_freqs = precompute_freqs_cis(
            dim=params.embed_dim // params.num_heads,
            end=params.max_seq_len,
            theta=params.rotary_theta,
        )
        # self.embedding = nn.Linear(params.input_dim, params.embed_dim)
        self.embedding = nn.Linear(params.patch_size, params.embed_dim)

        self.layers = nn.ModuleList()
        for _ in range(params.num_layers):
            self.layers.append(EncoderBlock(params))

        self.output_norm = nn.LayerNorm(normalized_shape=params.embed_dim)

        self.codebook = ProjectionCodebook(
            num_codebook_vectors=params.codebook_size,
            latent_dim=params.codebook_dim,
            beta=params.codebook_beta,
            embed_dim=params.embed_dim,
        )

    def patchfy(self, x):
        B, H, W = x.shape
        # x = x.reshape(
        #     (
        #         B,
        #         H // self.patch_size,
        #         self.patch_size,
        #         W // self.patch_size,
        #         self.patch_size,
        #     )
        # )
        # x = x.transpose(2, 3).reshape((B, -1, self.patch_size * self.patch_size))
        x = x.reshape((B, -1, self.patch_size))
        return x

    def forward(self, x):
        # normaliza antes
        x = self.input_norm(x)
        x = self.patchfy(x)
        x = self.embedding(x)

        B, seq_len, embed_dim = x.shape
        rotary_freqs = self.rotary_freqs[:seq_len].to(x.device)

        for layer in self.layers:
            x = layer(x, rotary_freqs)

        x = self.output_norm(x)

        # codebook
        vectors, indices, codebook_loss = self.codebook(x)
        return vectors, indices, codebook_loss


class Decoder(nn.Module):
    def __init__(self, params: ModelArgs):
        super().__init__()

        self.patch_size = params.patch_size
        self.rotary_freqs = precompute_freqs_cis(
            dim=params.embed_dim // params.num_heads,
            end=params.max_seq_len,
            theta=params.rotary_theta,
        )

        self.layers = nn.ModuleList()
        for _ in range(params.num_layers):
            self.layers.append(EncoderBlock(params))

        self.output_norm = nn.LayerNorm(normalized_shape=params.embed_dim)
        self.output_proj_1 = nn.Linear(params.embed_dim, params.embed_dim)
        self.output_proj_2 = nn.Linear(params.embed_dim, params.patch_size)
        # self.output_conv = nn.Conv2d(
        #     in_channels=1, out_channels=1, kernel_size=3, stride=1, padding=1
        # )

    def unpatchfy(self, x, H, W):
        B, patches, p2 = x.shape

        # x = x.reshape(
        #     (
        #         B,
        #         H // self.patch_size,
        #         W // self.patch_size,
        #         self.patch_size,
        #         self.patch_size,
        #     )
        # ).transpose(2, 3)
        x = x.reshape((B, H, W))
        return x

    def forward(self, x, H, W):
        # nao precisa de embeddings pq ja vai receber os embeddings do codebook
        B, seq_len, embed_dim = x.shape
        rotary_freqs = self.rotary_freqs[:seq_len].to(x.device)

        for layer in self.layers:
            x = layer(x, rotary_freqs)

        # x = self.output_norm(x)
        x = self.output_proj_1(x)
        x = F.tanh(self.output_proj_2(x))

        # unpatchfy
        x = self.unpatchfy(x, H, W)
        return x


class VQVit(nn.Module):
    def __init__(self, params: ModelArgs):
        super().__init__()

        self.encoder = Encoder(params)
        self.decoder = Decoder(params)

    def forward(self, x):
        B, H, W = x.shape

        vectors, indices, codebook_loss = self.encoder(x)
        x_ = self.decoder(vectors, H, W)

        l1_loss = torch.abs(x - x_).mean()
        l2_loss = torch.pow(x - x_, 2).mean()

        return x_, codebook_loss, l1_loss, l2_loss


class PatchConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, normalize: bool = True):
        super().__init__()

        self.layers = nn.ModuleList()
        self.layers.append(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            )
        )

        if normalize:
            self.layers.append(nn.BatchNorm2d(out_channels))

        self.layers.append(nn.LeakyReLU(negative_slope=0.2))

    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x


class PatchDiscriminator(nn.Module):
    """
    https://arxiv.org/pdf/1611.07004
    """

    def __init__(self, patch_len: int):
        super().__init__()

        self.patch_len = patch_len

        self.l0 = nn.Conv2d(
            in_channels=1, out_channels=64, kernel_size=3, stride=1, padding=1
        )
        # [1, 16, 16]
        self.l1 = PatchConvBlock(in_channels=64, out_channels=128, normalize=True)

        # [128, 8, 8]
        self.l2 = PatchConvBlock(in_channels=128, out_channels=128, normalize=True)

        # [128, 4, 4]
        self.l3 = PatchConvBlock(in_channels=128, out_channels=256, normalize=True)

        # [256, 2, 2]
        self.l4 = PatchConvBlock(in_channels=256, out_channels=512, normalize=True)

        # [512, 1, 1]
        self.cls = nn.Conv2d(
            in_channels=512, out_channels=1, kernel_size=1, padding=0, stride=1
        )

    def forward(self, x):
        # x deve ter shape [B, LEN, DIM]
        # quebra em patches
        # primeiro reshape
        B, LEN, DIM = x.shape

        # [B, len_w, len_h, patch, patch]
        # x = x.reshape(
        #     (
        #         B,
        #         LEN // self.patch_len,
        #         self.patch_len,
        #         DIM // self.patch_len,
        #         self.patch_len,
        #     )
        # ).transpose(2, 3)
        # x = x.reshape(
        #     (-1, 1, self.patch_len, self.patch_len)
        # )  # agora virou uma imagem boa de patches
        x = x.unsqueeze(1).transpose(2, 3)  # [B, 1, H, W]

        x = self.l0(x)
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        x = self.cls(x)
        # os patches se formaram naturalmente #[B, 1, H // patch_len, W // patch_len]
        # x = F.sigmoid(x)
        # x = F.relu(x)

        return x
