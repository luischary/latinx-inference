from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm


"""
Usando como base a implementacao original
https://github.com/jik876/hifi-gan/blob/master/models.py
"""


class CausalConv1d(nn.Module):
    """
    Uma camada de convolução 1D causal.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        dilation=1,
        padding=0,
        **kwargs
    ):
        super(CausalConv1d, self).__init__()

        # Calcula o padding necessário para a causalidade.
        # A quantidade de padding à esquerda deve ser (tamanho_kernel - 1) * dilatação
        self.causal_padding = (kernel_size - 1) * dilation

        # se ja tinha padding aplicado antes
        total_symmetric_padding = 2 * padding
        self.right_padding = max(0, total_symmetric_padding - self.causal_padding)

        # A camada de convolução em si. Note que o padding aqui é 0,
        # pois vamos aplicá-lo manualmente antes.
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            **kwargs
        )

    def forward(self, x):
        # x tem a forma (batch_size, channels, length)

        # 1. Aplicar o padding à esquerda da sequência (na última dimensão)
        # O formato de F.pad para 1D é (padding_esquerda, padding_direita)
        x_padded = F.pad(x, (self.causal_padding, self.right_padding))

        # 2. Aplicar a convolução no tensor com padding
        out = self.conv(x_padded)

        return out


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
        # shape do mel
        BATCH, MELS, LEN = x.shape
        x = self.input_conv(x)

        for l in self.layers:
            x = l(x)

        x = nn.functional.silu(x)
        x = self.last_conv(x)
        x = nn.functional.tanh(x)

        # trunca pq ele pode ter gerado um pouco mais do que deveria (conta do mel)
        limite = (LEN - 1) * 128
        x = x[:, :, :limite]
        return x


class PeriodDiscriminator(nn.Module):
    def __init__(self, configs: dict):
        super().__init__()

        self.period = configs["period"]

        self.convs = nn.ModuleList()
        last_out_channels = 1
        for i in range(configs["n_layers"]):
            self.convs.append(
                weight_norm(
                    nn.Conv2d(
                        last_out_channels,
                        configs["channels"][i],
                        (configs["kernels"][i], 1),
                        (configs["strides"][i], 1),
                        (configs["paddings"][i], 0),
                    )
                )
            )

            last_out_channels = configs["channels"][i]

        self.conv_post = weight_norm(
            nn.Conv2d(
                in_channels=last_out_channels,
                out_channels=1,
                kernel_size=(5, 1),
                stride=1,
                padding=(2, 0),
            )
        )

    def forward(self, x):
        fmap = []

        b, c, t = x.shape
        if t % self.period != 0:  # precisa fazer um paddingzinho
            divisao = t // self.period
            sobra = t - divisao * self.period
            n_pad = self.period - sobra
            # n_pad = t % self.period
            x = nn.functional.pad(x, (0, n_pad), value=0)
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)

        for l in self.convs:
            x = l(x)
            x = nn.functional.silu(x)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)

        return x, fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, configs: List[dict]):
        super().__init__()

        self.discriminators = nn.ModuleList([PeriodDiscriminator(c) for c in configs])

    def forward(self, y, y_hat):
        d_hat = []
        d_real = []

        fmap_hat = []
        fmap_real = []

        for d in self.discriminators:
            disc_real, features_real = d(y)
            disc_hat, features_hat = d(y_hat)

            d_hat.append(disc_hat)
            d_real.append(disc_real)

            fmap_hat.append(features_hat)
            fmap_real.append(features_real)

        return d_real, d_hat, fmap_real, fmap_hat


class AudioWaveDiscriminator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(1, 128, 15, 1, padding=7)),
                weight_norm(nn.Conv1d(128, 128, 41, 2, groups=4, padding=20)),
                weight_norm(nn.Conv1d(128, 256, 41, 2, groups=16, padding=20)),
                weight_norm(nn.Conv1d(256, 512, 41, 4, groups=16, padding=20)),
                weight_norm(nn.Conv1d(512, 1024, 41, 4, groups=16, padding=20)),
                weight_norm(nn.Conv1d(1024, 1024, 41, 1, groups=16, padding=20)),
                weight_norm(nn.Conv1d(1024, 1024, 5, 1, padding=2)),
            ]
        )
        self.conv_post = weight_norm(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x):
        fmap = []
        for l in self.convs:
            x = l(x)
            x = nn.functional.silu(x)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)

        return x, fmap


class MultiScaleDiscriminator(torch.nn.Module):
    def __init__(self):
        super(MultiScaleDiscriminator, self).__init__()
        self.discriminators = nn.ModuleList(
            [
                AudioWaveDiscriminator(),
                AudioWaveDiscriminator(),
                AudioWaveDiscriminator(),
            ]
        )
        self.meanpools = nn.ModuleList(
            [nn.AvgPool1d(4, 2, padding=2), nn.AvgPool1d(4, 2, padding=2)]
        )

    def forward(self, y, y_hat):
        d_hat = []
        d_real = []

        fmap_hat = []
        fmap_real = []
        for i, d in enumerate(self.discriminators):
            if i != 0:
                y = self.meanpools[i - 1](y)
                y_hat = self.meanpools[i - 1](y_hat)
            disc_real, features_real = d(y)
            disc_hat, features_hat = d(y_hat)
            d_hat.append(disc_hat)
            d_real.append(disc_real)
            fmap_hat.append(features_hat)
            fmap_real.append(features_real)

        return d_real, d_hat, fmap_real, fmap_hat


# def feature_loss(fmap_r, fmap_g):
#     loss = 0
#     for dr, dg in zip(fmap_r, fmap_g):
#         for rl, gl in zip(dr, dg):
#             loss += torch.mean(torch.abs(rl - gl))

#     return loss


def feature_loss(fmap_r, fmap_g):
    loss = 0
    contagem = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss += torch.mean(torch.abs(rl - gl))
            contagem += 1

    return loss / contagem


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    r_losses = []
    g_losses = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1 - dr) ** 2)
        g_loss = torch.mean(dg**2)
        loss += r_loss + g_loss
        r_losses.append(r_loss.item())
        g_losses.append(g_loss.item())

    return loss, r_losses, g_losses


def generator_loss(disc_outputs):
    loss = 0
    gen_losses = []
    for dg in disc_outputs:
        l = torch.mean((1 - dg) ** 2)
        gen_losses.append(l)
        loss += l

    return loss, gen_losses
