# implementando Bloco da mobilenet v2
# https://arxiv.org/pdf/1801.04381

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.image.SENet import SqueezeExcitationBlock
from models.image.commom_blocks import Upsampler


class MobileBlock(nn.Module):
    def __init__(
        self,
        se_reduction: int,
        input_channels: int,
        expansion_factor: int = 6,
    ):
        super().__init__()

        inner_channels = expansion_factor * input_channels
        self.conv_1 = nn.Conv2d(
            in_channels=input_channels,
            out_channels=inner_channels,
            kernel_size=1,
            padding=0,
            stride=1,
        )

        self.inner_norm = nn.GroupNorm(
            num_groups=inner_channels, num_channels=inner_channels
        )

        self.deepthwise = nn.Conv2d(
            in_channels=inner_channels,
            out_channels=input_channels,
            kernel_size=3,
            groups=input_channels,  # deepthwise,
            padding=1,
        )

        self.conv_2 = nn.Conv2d(
            in_channels=input_channels,
            out_channels=input_channels,
            kernel_size=1,
            padding=0,
            stride=1,
        )

        self.se_layer = SqueezeExcitationBlock(
            input_channels=input_channels,
            reduction=se_reduction,
        )

        self.out_norm = nn.BatchNorm2d(num_features=input_channels)

    def forward(self, x):
        y = F.silu(self.conv_1(x))
        y = self.inner_norm(y)
        y = F.silu(self.deepthwise(y))
        y = self.conv_2(y)
        y = self.se_layer(y)

        return self.out_norm(x + y)


class MobileBlockWithStride(nn.Module):
    def __init__(
        self,
        se_reduction: int,
        input_channels: int,
        output_channels: int = None,  # essa classe tem isso para podermos aumentar os canais
        expansion_factor: int = 6,
    ):
        super().__init__()

        inner_channels = expansion_factor * input_channels
        if output_channels is None:
            output_channels = input_channels

        self.conv_1 = nn.Conv2d(
            in_channels=input_channels,
            out_channels=inner_channels,
            kernel_size=1,
            padding=0,
            stride=1,
        )

        self.inner_norm = nn.GroupNorm(
            num_groups=inner_channels, num_channels=inner_channels
        )

        self.deepthwise = nn.Conv2d(
            in_channels=inner_channels,
            out_channels=input_channels,
            kernel_size=3,
            groups=input_channels,  # deepthwise,
            padding=1,
            stride=2,
        )

        self.conv_2 = nn.Conv2d(
            in_channels=input_channels,
            out_channels=output_channels,
            kernel_size=1,
            padding=0,
            stride=1,
        )

        self.se_layer = SqueezeExcitationBlock(
            input_channels=output_channels,
            reduction=se_reduction,
        )

        self.out_norm = nn.BatchNorm2d(num_features=output_channels)

    def forward(self, x):
        y = F.silu(self.conv_1(x))
        y = self.inner_norm(y)
        y = F.silu(self.deepthwise(y))
        y = self.conv_2(y)
        y = self.se_layer(y)

        return self.out_norm(y)


class MobileBlockWithUpsample(nn.Module):
    def __init__(
        self,
        se_reduction: int,
        input_channels: int,
        output_channels: int = None,  # essa classe tem isso para podermos aumentar os canais
        expansion_factor: int = 6,
    ):
        super().__init__()

        inner_channels = expansion_factor * input_channels
        if output_channels is None:
            output_channels = input_channels

        self.conv_1 = nn.Conv2d(
            in_channels=input_channels,
            out_channels=inner_channels,
            kernel_size=1,
            padding=0,
            stride=1,
        )

        self.inner_norm = nn.GroupNorm(
            num_groups=inner_channels, num_channels=inner_channels
        )

        self.upsample = Upsampler(
            in_channels=inner_channels, out_channels=inner_channels
        )

        self.deepthwise = nn.Conv2d(
            in_channels=inner_channels,
            out_channels=input_channels,
            kernel_size=3,
            groups=input_channels,  # deepthwise,
            padding=1,
        )

        self.conv_2 = nn.Conv2d(
            in_channels=input_channels,
            out_channels=output_channels,
            kernel_size=1,
            padding=0,
            stride=1,
        )

        self.se_layer = SqueezeExcitationBlock(
            input_channels=output_channels,
            reduction=se_reduction,
        )

        self.out_norm = nn.BatchNorm2d(num_features=output_channels)

    def forward(self, x):
        y = F.silu(self.conv_1(x))
        y = self.inner_norm(y)
        y = self.upsample(y)
        y = F.silu(self.deepthwise(y))
        y = self.conv_2(y)
        y = self.se_layer(y)

        return self.out_norm(y)


class MobileGroup(nn.Module):
    def __init__(
        self,
        se_reduction: int,
        input_channels: int,
        output_channels: int,
        expansion_factor: int = 6,
        num_blocks: int = 1,
        dropout: float = 0.1,
        downsample: bool = True,  # aplica o stride de 2
        upsample: bool = False,
    ):
        super().__init__()

        self.norm = nn.BatchNorm2d(num_features=input_channels)

        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList()
        if downsample:
            self.blocks.append(
                MobileBlockWithStride(
                    se_reduction=se_reduction,
                    input_channels=input_channels,
                    output_channels=output_channels,
                    expansion_factor=expansion_factor,
                )
            )
        elif upsample:
            self.blocks.append(
                MobileBlockWithUpsample(
                    se_reduction=se_reduction,
                    input_channels=input_channels,
                    output_channels=output_channels,
                    expansion_factor=expansion_factor,
                )
            )

        for _ in range(num_blocks):
            self.blocks.append(
                MobileBlock(
                    se_reduction=se_reduction,
                    input_channels=output_channels,
                    expansion_factor=expansion_factor,
                )
            )

    def forward(self, x):
        x = self.norm(x)
        for layer in self.blocks:
            x = layer(x)
        return self.dropout(x)
