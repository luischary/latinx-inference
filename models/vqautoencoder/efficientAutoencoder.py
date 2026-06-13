from dataclasses import dataclass
from typing import List, Tuple

import torch.nn as nn
import torch

from models.image.MobileNet import MobileGroup
from models.vqautoencoder.codebook import Codebook, HCodebook, ProjectionCodebook


@dataclass
class ConvEncoderParams:
    se_reduction: int = 4
    expansion_factor: int = 4
    n_downscale_steps: int = 4
    n_resblocks: int = 1
    n_channels: int = 32
    channel_multiples: Tuple = (1, 2, 3, 4)
    input_channels: int = 1
    output_channels: int = 512
    dropout: float = 0.1


class VQEncoder(nn.Module):
    """
    Reduces the (3, W, W) to (3, w, w)
    """

    def __init__(self, params: ConvEncoderParams):
        super().__init__()
        self.input_norm = nn.BatchNorm2d(1)
        # primeiro um input so pra normalizar a quantidade de canais
        # entra [B, 3, w, w] sai [B, n_channels, w, w]
        self.input_layer = nn.Conv2d(
            in_channels=params.input_channels,
            out_channels=params.n_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.blocks = nn.ModuleList()
        in_channels = params.n_channels
        for block_idx in range(params.n_downscale_steps):
            # calcula quanto devera ser a quantidade de out channels
            out_channels = params.channel_multiples[block_idx] * params.n_channels
            # cria o bloco
            self.blocks.append(
                MobileGroup(
                    se_reduction=params.se_reduction,
                    input_channels=in_channels,
                    output_channels=out_channels,
                    expansion_factor=params.expansion_factor,
                    num_blocks=params.n_resblocks,
                    dropout=params.dropout,
                    downsample=True,
                    upsample=False,
                )
            )
            # atualiza o in_channels
            in_channels = out_channels

        block_in = out_channels

        self.encode_layer = nn.Conv2d(
            in_channels=block_in,
            out_channels=params.output_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )

    def forward(self, img):
        img = self.input_norm(img)
        img = self.input_layer(img)

        for block in self.blocks:
            img = block(img)

        z = self.encode_layer(img)
        return z


@dataclass
class ConvDecoderParams:
    se_reduction: int = 4
    expansion_factor: int = 6
    dropout: float = 0.1
    n_upscale_steps: int = 4
    n_channels: int = 32
    n_resblocks: int = 1
    channel_multiples: Tuple = (4, 3, 2, 1)
    out_channels: int = 1
    input_channels: int = 512


class VQDecoder(nn.Module):
    def __init__(self, params: ConvDecoderParams):
        super().__init__()
        # normaliza para a quantidade de canais internos
        block_in = params.channel_multiples[0] * params.n_channels
        self.input_layer = nn.Conv2d(
            in_channels=params.input_channels,
            out_channels=block_in,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # agora sim os upsamples
        self.blocks = nn.ModuleList()
        for block_idx in range(params.n_upscale_steps):
            # calcula quantos canais precisa ter na saida
            block_out = params.channel_multiples[block_idx] * params.n_channels
            self.blocks.append(
                MobileGroup(
                    se_reduction=params.se_reduction,
                    input_channels=block_in,
                    output_channels=block_out,
                    expansion_factor=params.expansion_factor,
                    num_blocks=params.n_resblocks,
                    dropout=params.dropout,
                    downsample=False,
                    upsample=True,
                )
            )

            # atualiza o block in
            block_in = block_out

        self.last = nn.Conv2d(
            in_channels=block_in,
            out_channels=params.out_channels,
            kernel_size=1,
            padding=0,
            stride=1,
        )

    def forward(self, encoded):
        img = self.input_layer(encoded)

        for block in self.blocks:
            img = block(img)

        img = self.last(img)
        return img


class VQAutoEncoder(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()

        self.codebook = ProjectionCodebook(
            num_codebook_vectors=16384,
            latent_dim=8,
            embed_dim=512,
            beta=0.25,
        )

        self.encoder = VQEncoder(ConvEncoderParams())

        self.decoder = VQDecoder(ConvDecoderParams())

    def forward(self, x):
        """
        shape x - [B, L, EMB]
        precisa ser [B, 1, EMB, L]
        """
        B, L, D = x.shape
        x = x.unsqueeze(1).transpose(2, 3)

        encoded = self.encoder(x)
        # encoded shape - [B, 512, 5, 32]... para o codebook precisa ser [B, 5, 32, 512]
        encoded = encoded.permute(0, 2, 3, 1).contiguous()
        z_q, min_encoding_indices, codebook_loss = self.codebook(encoded)
        # shape z_q = [B, 5, 32, 512]... vamos voltar a ser imagem [B, 512, 5, 32]
        z_q = z_q.permute(0, 3, 1, 2)

        x_ = self.decoder(z_q)

        l1_loss = torch.abs(x - x_).mean()
        l2_loss = torch.pow(x - x_, 2).mean()

        # retorna o x como o vit faria
        # [B, 1, 80, 512] -> [B, 512, 80]
        x_ = x_.squeeze().transpose(1, 2)
        return x_, codebook_loss, l1_loss, l2_loss
