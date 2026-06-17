"""
https://github.com/dome272/VQGAN-pytorch/blob/main/encoder.py

Contains the encoder implementation of VQGAN. 

The encoder is highly inspired by the - Denoising Diffusion Probabilistic Models - https://arxiv.org/abs/2006.11239
According to the official implementation. 
"""

# Importing Libraries
import torch
import torch.nn as nn

from models.image.common_2 import (
    DownsampleBlock,
    GroupNorm,
    NonLocalBlock,
    ResidualBlock,
    Swish,
    UpsampleBlock,
)
from models.vqautoencoder.codebook import ProjectionCodebook


class Encoder(nn.Module):
    """
    The encoder part of the VQGAN.

    Args:
        img_channels (int): Number of channels in the input image.
        image_size (int): Size of the input image, only used in encoder (height or width ).
        latent_channels (int): Number of channels in the latent vector.
        intermediate_channels (list): List of channels in the intermediate layers.
        num_residual_blocks (int): Number of residual blocks b/w each downsample block.
        dropout (float): Dropout probability for residual blocks.
        attention_resolution (list): tensor size ( height or width ) at which to add attention blocks
    """

    def __init__(
        self,
        img_channels: int = 3,
        image_size: int = 256,
        latent_channels: int = 256,
        intermediate_channels: list = [128, 128, 256, 256, 512],
        num_residual_blocks: int = 2,
        dropout: float = 0.0,
        attention_resolution: list = [16],
    ):
        super().__init__()

        # Inserting first intermediate channel to index 0
        intermediate_channels.insert(0, intermediate_channels[0])

        # Appends all the layers to this list
        layers = []

        # Addingt the first conv layer increase input channels to the first intermediate channels
        layers.append(
            nn.Conv2d(
                img_channels,
                intermediate_channels[0],
                kernel_size=3,
                stride=1,
                padding=1,
            )
        )

        # Loop over the intermediate channels except the last one
        for n in range(len(intermediate_channels) - 1):
            in_channels = intermediate_channels[n]
            out_channels = intermediate_channels[n + 1]

            # Adding the residual blocks for each channel
            for _ in range(num_residual_blocks):
                layers.append(ResidualBlock(in_channels, out_channels, dropout=dropout))
                in_channels = out_channels

                # Once we have downsampled the image to the size in attention resolution, we add attention blocks
                if image_size in attention_resolution:
                    layers.append(NonLocalBlock(in_channels))

            # only downsample for the first n-2 layers, and decrease the input size by a factor of 2
            if n != len(intermediate_channels) - 2:
                layers.append(DownsampleBlock(in_channels=intermediate_channels[n + 1]))
                image_size = image_size // 2  # Downsample by a factor of 2

        in_channels = intermediate_channels[-1]
        layers.extend(
            [
                ResidualBlock(
                    in_channels=in_channels, out_channels=in_channels, dropout=dropout
                ),
                NonLocalBlock(in_channels=in_channels),
                ResidualBlock(
                    in_channels=in_channels, out_channels=in_channels, dropout=dropout
                ),
                GroupNorm(in_channels=in_channels),
                Swish(),
                # increase the channels upto the latent vector channels
                nn.Conv2d(
                    in_channels, latent_channels, kernel_size=3, stride=1, padding=1
                ),
            ]
        )
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


"""
https://github.com/dome272/VQGAN-pytorch/blob/main/decoder.py

Contains the decoder implementation of VQGAN.

The decoder architecture is also highly inspired by the - Denoising Diffusion Probabilistic Models - https://arxiv.org/abs/2006.11239
According to the official implementation.  
"""


class Decoder(nn.Module):
    """
    The decoder part of the VQGAN.

    The implementation is similar to the encoder but inverse, to produce an image from a latent vector.

    Args:
        img_channels (int): Number of channels in the output image.
        latent_channels (int): Number of channels in the latent vector.
        latent_size (int): Size of the latent vector.
        intermediate_channels (list): List of channels in the intermediate layers.
        num_residual_blocks (int): Number of residual blocks b/w each downsample block.
        dropout (float): Dropout probability for residual blocks.
        attention_resolution (list): tensor size ( height or width ) at which to add attention blocks
    """

    def __init__(
        self,
        img_channels: int = 3,
        latent_channels: int = 256,
        latent_size: int = 16,
        intermediate_channels: list = [128, 128, 256, 256, 512],
        num_residual_blocks: int = 3,
        dropout: float = 0.0,
        attention_resolution: list = [16],
    ):
        super().__init__()

        # Reverse the list to get the correct order of decoder layer channels
        intermediate_channels = intermediate_channels[::-1]

        # Appends all the layers to this list
        layers = []

        # Adding the first conv layer to increase the input channels to the first intermediate channels
        in_channels = intermediate_channels[0]
        layers.extend(
            [
                nn.Conv2d(
                    latent_channels,
                    intermediate_channels[0],
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ),
                ResidualBlock(
                    in_channels=in_channels, out_channels=in_channels, dropout=dropout
                ),
                NonLocalBlock(in_channels=in_channels),
                ResidualBlock(
                    in_channels=in_channels, out_channels=in_channels, dropout=dropout
                ),
            ]
        )

        # Loop over the intermediate channels
        for n in range(len(intermediate_channels)):
            out_channels = intermediate_channels[n]

            # adding the residual blocks
            for _ in range(num_residual_blocks):
                layers.append(ResidualBlock(in_channels, out_channels, dropout=dropout))
                in_channels = out_channels

                # adding the non local block
                if latent_size in attention_resolution:
                    layers.append(NonLocalBlock(in_channels))

            # Due to conv in first layer, do not upsample
            if n != 0:
                layers.append(UpsampleBlock(in_channels=in_channels))
                latent_size = latent_size * 2  # Upsample by a factor of 2

        # Adding rest of the layers
        layers.extend(
            [
                GroupNorm(in_channels=in_channels),
                Swish(),
                nn.Conv2d(
                    in_channels, img_channels, kernel_size=3, stride=1, padding=1
                ),
            ]
        )
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class VQAutoEncoder(nn.Module):
    def __init__(self, params: dict):
        super().__init__()

        self.codebook = ProjectionCodebook(**params["codebook_params"])

        self.encoder = Encoder(**params["encoder_params"])

        self.decoder = Decoder(**params["decoder_params"])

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

        l1_loss = torch.abs(x - x_)
        l2_loss = torch.pow(x - x_, 2).mean()

        # retorna o x como o vit faria
        # [B, 1, 80, 512] -> [B, 512, 80]
        x_ = x_.squeeze().transpose(1, 2)
        return x_, codebook_loss, l1_loss, l2_loss

    def encode(self, x):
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

        # volta para o shape original
        return min_encoding_indices.reshape(encoded.shape[:-1])

    def decode(self, x):
        """
        Recebe os indices do codebook [B, H, W]
        Retorna [B, C, H, W]
        """
        img = self.codebook.embedding(x)
        img = self.codebook.proj_out(img)  # virou [B, H, W, C]
        # transofoema em [B, C, H, W]
        img = img.permute(0, 3, 1, 2)
        return self.decoder(img)
