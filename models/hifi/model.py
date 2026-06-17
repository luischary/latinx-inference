from typing import List

import torch.nn as nn
from torch.nn.utils import weight_norm


"""
Usando como base a implementacao original
https://github.com/jik876/hifi-gan/blob/master/models.py
"""


def init_weights(m, mean=0.0, std=0.01):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        m.weight.data.normal_(mean, std)


class MRFSubBlock(nn.Module):
    def __init__(
        self, kernel_size: int, n_channels: int, paddings: List, dilations: List
    ):
        super().__init__()

        self.activation = nn.functional.silu

        self.convs_1 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        in_channels=n_channels,
                        out_channels=n_channels,
                        kernel_size=kernel_size,
                        stride=1,
                        padding=paddings[0],
                        dilation=dilations[0],
                    )
                ),
                weight_norm(
                    nn.Conv1d(
                        in_channels=n_channels,
                        out_channels=n_channels,
                        kernel_size=kernel_size,
                        stride=1,
                        padding=paddings[1],
                        dilation=dilations[1],
                    )
                ),
                weight_norm(
                    nn.Conv1d(
                        in_channels=n_channels,
                        out_channels=n_channels,
                        kernel_size=kernel_size,
                        stride=1,
                        padding=paddings[2],
                        dilation=dilations[2],
                    )
                ),
            ]
        )
        self.convs_1.apply(init_weights)

        self.convs_2 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        in_channels=n_channels,
                        out_channels=n_channels,
                        kernel_size=kernel_size,
                        stride=1,
                        padding=paddings[0],
                        dilation=dilations[0],
                    )
                ),
                weight_norm(
                    nn.Conv1d(
                        in_channels=n_channels,
                        out_channels=n_channels,
                        kernel_size=kernel_size,
                        stride=1,
                        padding=paddings[0],
                        dilation=dilations[0],
                    )
                ),
                weight_norm(
                    nn.Conv1d(
                        in_channels=n_channels,
                        out_channels=n_channels,
                        kernel_size=kernel_size,
                        stride=1,
                        padding=paddings[0],
                        dilation=dilations[0],
                    )
                ),
            ]
        )
        self.convs_2.apply(init_weights)

    def forward(self, x):
        for c1, c2 in zip(self.convs_1, self.convs_2):
            xt = self.activation(x)
            xt = c1(xt)
            xt = self.activation(xt)
            xt = c2(xt)
            x = x + xt
        return x


class MRFBlock(nn.Module):
    def __init__(self, n_channels):
        super().__init__()

        self.block_1 = MRFSubBlock(
            kernel_size=3,
            n_channels=n_channels,
            paddings=[1, 3, 5],
            dilations=[1, 3, 5],
        )

        self.block_2 = MRFSubBlock(
            kernel_size=7,
            n_channels=n_channels,
            paddings=[3, 9, 15],
            dilations=[1, 3, 5],
        )

        self.block_3 = MRFSubBlock(
            kernel_size=11,
            n_channels=n_channels,
            paddings=[5, 15, 25],
            dilations=[1, 3, 5],
        )

    def forward(self, x):
        x1 = self.block_1(x)
        x2 = self.block_2(x)
        x3 = self.block_3(x)

        x = (x1 + x2 + x3) / 3
        return x


class GeneratorBlock(nn.Module):
    def __init__(self, configs: dict):
        super().__init__()

        self.activation = nn.functional.silu

        self.upsample = nn.ConvTranspose1d(
            in_channels=configs["in_channels"],
            out_channels=configs["out_channels"],
            kernel_size=configs["upsample_kernel_size"],
            stride=configs["upsample_stride"],
            padding=configs["upsample_padding"],
        )

        self.mrf = MRFBlock(n_channels=configs["out_channels"])

    def forward(self, x):
        x = self.activation(x)
        x = self.upsample(x)
        x = self.mrf(x)

        return x


class Generator(nn.Module):
    def __init__(self, configs: List, n_mels: int = 80, model_dim: int = 128):
        super().__init__()

        self.input_conv = nn.Conv1d(
            in_channels=n_mels,
            out_channels=model_dim,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.layers = nn.ModuleList()
        last_out_channels = None
        for config in configs:
            self.layers.append(GeneratorBlock(configs=config))
            last_out_channels = config["out_channels"]

        self.last_conv = nn.Conv1d(
            in_channels=last_out_channels,
            out_channels=1,
            kernel_size=7,
            stride=1,
            padding=3,
            dilation=1,
        )

        self.last_conv.apply(init_weights)

    def forward(self, x):
        _, _, length = x.shape
        x = self.input_conv(x)

        for l in self.layers:
            x = l(x)

        x = nn.functional.silu(x)
        x = self.last_conv(x)
        x = nn.functional.tanh(x)

        limite = (length - 1) * 128
        x = x[:, :, :limite]
        return x
