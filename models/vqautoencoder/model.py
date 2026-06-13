from typing import List
from dataclasses import dataclass


import torch
import torch.nn as nn
import numpy as np

from models.image.commom_blocks import (
    ContractingStep,
    ExpansiveStep,
    AttentionBlock,
    zero_module,
    ResBlock,
    ConvBlock,
    NewAttentionBlock,
)
from models.vqautoencoder.codebook import Codebook, HCodebook, ProjectionCodebook


@dataclass
class ConvEncoderParams:
    n_downscale_steps: int = 2
    n_resblocks: int = 2
    n_channels: int = 128
    channel_multiples: List = [2, 4]
    input_channels: int = 3
    output_channels: int = 3
    n_attention_heads: int = 8


class VQEncoder(nn.Module):
    """
    Reduces the (3, W, W) to (3, w, w)
    """

    def __init__(self, params: ConvEncoderParams):

        super().__init__()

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
                ContractingStep(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    n_blocks=params.n_resblocks,
                    use_cond_embed=False,
                    self_attention=False,
                )
            )
            # atualiza o in_channels
            in_channels = out_channels

        # no final vamos fazer resblock + attention + resblock + normaliza + convolucao
        block_in = out_channels
        self.final_resblock_1 = ResBlock(
            in_channels=block_in, out_channels=block_in, bias=False, normalize=False
        )
        self.final_attention = NewAttentionBlock(
            n_heads=params.n_attention_heads,
            n_channels=block_in,
            use_cross_attention=False,
        )
        self.final_resblock_2 = ResBlock(
            in_channels=block_in, out_channels=block_in, bias=False, normalize=False
        )
        self.final_normalize = nn.GroupNorm(num_groups=32, num_channels=block_in)
        self.encode_layer = nn.Conv2d(
            in_channels=block_in,
            out_channels=params.output_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

    def forward(self, img):
        img = self.input_layer(img)

        for block in self.blocks:
            img = block(img)

        # no final vamos fazer resblock + attention + resblock + normaliza + convolucao
        # igual a parte middle da unet
        img = self.final_resblock_1(img)
        img = self.final_attention(img)
        img = self.final_resblock_2(img)
        img = self.final_normalize(img)

        z = self.encode_layer(img)
        return z


class VQDecoder(nn.Module):
    def __init__(
        self,
        n_upscale_steps: int = 2,
        n_channels: int = 128,
        n_resblocks: int = 2,
        channel_multiples: List = [4, 2],
        out_channels: int = 3,
        input_channels: int = 3,
        n_attention_heads: int = 8,
    ):
        super().__init__()
        # normaliza para a quantidade de canais internos
        block_in = channel_multiples[0] * n_channels
        self.input_layer = nn.Conv2d(
            in_channels=input_channels,
            out_channels=block_in,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        # middle igual a unet
        self.start_resblock_1 = ResBlock(
            in_channels=block_in, out_channels=block_in, bias=False, normalize=False
        )
        self.start_attention = NewAttentionBlock(
            n_heads=n_attention_heads, n_channels=block_in, use_cross_attention=False
        )
        self.start_resblock_2 = ResBlock(
            in_channels=block_in, out_channels=block_in, bias=False, normalize=False
        )

        # agora sim os upsamples
        self.blocks = nn.ModuleList()
        for block_idx in range(n_upscale_steps):
            # calcula quantos canais precisa ter na saida
            block_out = channel_multiples[block_idx] * n_channels
            self.blocks.append(
                ExpansiveStep(
                    in_channels=block_in,
                    out_channels=block_out,
                    n_blocks=n_resblocks,
                    self_attention=False,
                    use_cond_embed=False,
                )
            )

            # atualiza o block in
            block_in = block_out

        self.last = ConvBlock(
            in_channels=block_out,
            out_channels=out_channels,
            bias=False,
            groups=1,
            normalize=False,
        )

    def forward(self, encoded):
        img = self.input_layer(encoded)
        # middle
        img = self.start_resblock_1(img)
        img = self.start_attention(img)
        img = self.start_resblock_2(img)

        for block in self.blocks:
            img = block(img)

        img = self.last(img)
        return img


class VQAutoEncoder(nn.Module):
    def __init__(
        self,
        n_downscale_steps: int = 2,
        input_channels: int = 3,
        output_channels: int = 3,
        n_resblocks: int = 2,
        n_channels: int = 128,
        encoder_channel_multiples: List = [2, 4],
        encoder_output_channels: int = 3,
        decoder_channel_multiples: List = [4, 2],
        n_attention_heads: int = 8,
        num_codebook_vectors=8192,
        latent_dim=16,
        beta=0.25,
        hierarchical: bool = True,
        num_codebooks: int = 8,
        codebooks_vectors: List = None,
    ):
        super().__init__()

        if hierarchical:
            self.codebook = HCodebook(
                num_codebooks=num_codebooks,
                num_codebook_vectors=num_codebook_vectors,
                latent_dim=latent_dim,
                beta=beta,
                codebooks_vectors=codebooks_vectors,
            )
        else:
            self.codebook = ProjectionCodebook(
                num_codebook_vectors=num_codebook_vectors,
                latent_dim=latent_dim,
                embed_dim=encoder_output_channels,
            )

        self.encoder = VQEncoder(
            n_downscale_steps=n_downscale_steps,
            n_resblocks=n_resblocks,
            n_channels=n_channels,
            channel_multiples=encoder_channel_multiples,
            input_channels=input_channels,
            n_attention_heads=n_attention_heads,
            output_channels=encoder_output_channels,
        )

        self.decoder = VQDecoder(
            n_upscale_steps=n_downscale_steps,
            n_channels=n_channels,
            n_resblocks=n_resblocks,
            channel_multiples=decoder_channel_multiples,
            out_channels=output_channels,
            input_channels=encoder_output_channels,
            n_attention_heads=n_attention_heads,
        )

    def forward(self, img):
        encoded = self.encoder(img)
        z_q, min_encoding_indices, codebook_loss = self.codebook(encoded)
        img = self.decoder(z_q)
        img = torch.clamp(img, -1.0, 1.0)
        return encoded, img, codebook_loss


class VQDiscriminator(nn.Module):
    def __init__(
        self,
        input_dim=(3, 64, 64),
        n_layers: int = 5,
        n_channels: int = 128,
        n_blocks: int = 2,
    ):
        super().__init__()

        self.start_layer = nn.Conv2d(
            in_channels=input_dim[0],
            out_channels=n_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.blocks = nn.ModuleList()
        for i in range(n_layers):
            self.blocks.append(
                ContractingStep(
                    in_channels=n_channels,
                    out_channels=n_channels,
                    n_blocks=n_blocks,
                    self_attention=False,
                    use_cond_embed=False,
                )
            )
        self.pre_activation = nn.SiLU()
        self.last_layer = nn.Conv2d(n_channels, 1, 3, 1, 1)

    def forward(self, x):
        img = self.start_layer(x)

        for block in self.blocks:
            img = block(img)

        logit = self.last_layer(self.pre_activation(img))
        return torch.sigmoid(logit)


class VQEncoderOnly(nn.Module):
    def __init__(
        self,
        n_downscale_steps: int = 2,
        input_channels: int = 3,
        output_channels: int = 3,
        n_resblocks: int = 2,
        n_channels: int = 128,
        encoder_channel_multiples: List = [2, 4],
        encoder_output_channels: int = 3,
        decoder_channel_multiples: List = [4, 2],
        n_attention_heads: int = 8,
        num_codebook_vectors=8192,
        latent_dim=6,
        beta=0.25,
        hierarchical: bool = True,
        num_codebooks: int = 8,
        codebooks_vectors: List = None,
    ):
        super().__init__()

        if hierarchical:
            self.codebook = HCodebook(
                num_codebooks=num_codebooks,
                num_codebook_vectors=num_codebook_vectors,
                latent_dim=latent_dim,
                beta=beta,
                codebooks_vectors=codebooks_vectors,
            )
        else:
            self.codebook = Codebook(
                num_codebook_vectors=num_codebook_vectors,
                latent_dim=latent_dim,
                beta=beta,
            )

        self.encoder = VQEncoder(
            n_downscale_steps=n_downscale_steps,
            n_resblocks=n_resblocks,
            n_channels=n_channels,
            channel_multiples=encoder_channel_multiples,
            input_channels=input_channels,
            n_attention_heads=n_attention_heads,
            output_channels=encoder_output_channels,
        )

        self.decoder = VQDecoder(
            n_upscale_steps=n_downscale_steps,
            n_channels=n_channels,
            n_resblocks=n_resblocks,
            channel_multiples=decoder_channel_multiples,
            out_channels=output_channels,
            input_channels=encoder_output_channels,
            n_attention_heads=n_attention_heads,
        )

    def forward(self, img, codebook=True):
        encoded = self.encoder(img)
        if codebook:
            encoded, _, _ = self.codebook(encoded)
        return encoded


class VQDecoderOnly(nn.Module):
    def __init__(
        self,
        n_downscale_steps: int = 2,
        input_channels: int = 3,
        output_channels: int = 3,
        n_resblocks: int = 2,
        n_channels: int = 128,
        encoder_channel_multiples: List = [2, 4],
        encoder_output_channels: int = 3,
        decoder_channel_multiples: List = [4, 2],
        n_attention_heads: int = 8,
        num_codebook_vectors=8192,
        latent_dim=6,
        beta=0.25,
        hierarchical: bool = True,
        num_codebooks: int = 8,
        codebooks_vectors: List = None,
    ):
        super().__init__()

        if hierarchical:
            self.codebook = HCodebook(
                num_codebooks=num_codebooks,
                num_codebook_vectors=num_codebook_vectors,
                latent_dim=latent_dim,
                beta=beta,
                codebooks_vectors=codebooks_vectors,
            )
        else:
            self.codebook = Codebook(
                num_codebook_vectors=num_codebook_vectors,
                latent_dim=latent_dim,
                beta=beta,
            )

        self.encoder = VQEncoder(
            n_downscale_steps=n_downscale_steps,
            n_resblocks=n_resblocks,
            n_channels=n_channels,
            channel_multiples=encoder_channel_multiples,
            input_channels=input_channels,
            n_attention_heads=n_attention_heads,
            output_channels=encoder_output_channels,
        )

        self.decoder = VQDecoder(
            n_upscale_steps=n_downscale_steps,
            n_channels=n_channels,
            n_resblocks=n_resblocks,
            channel_multiples=decoder_channel_multiples,
            out_channels=output_channels,
            input_channels=encoder_output_channels,
            n_attention_heads=n_attention_heads,
        )

    def forward(self, encoded):
        z_q, _, _ = self.codebook(encoded)
        img = self.decoder(z_q)
        img = torch.clamp(img, -1.0, 1.0)
        return img
