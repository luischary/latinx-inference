# implementando Squeeze and Excitation Networks
# https://arxiv.org/pdf/1709.01507

import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcitationBlock(nn.Module):
    def __init__(self, input_channels: int, reduction: int):
        super().__init__()

        # input - C, W, H
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # x - C, 1, 1
        reducted_channels = input_channels // reduction
        self.fc_1 = nn.Linear(input_channels, reducted_channels)
        self.fc_2 = nn.Linear(reducted_channels, input_channels)

    def forward(self, x):
        B, C, W, H = x.shape
        # aplica o pooling
        y = self.pool(x)
        y = y.reshape((B, -1))
        y = F.relu(self.fc_1(y))
        y = F.sigmoid(self.fc_2(y))

        # arruma o shape do y para poder multiplicar pela imagem
        y = y.reshape((B, 1, 1, -1))
        # transpoe o x de B, C, W, H para B, W, H, C
        # para aplicar o scale
        x_t = x.permute(0, 2, 3, 1)
        y = x_t * y
        # volta a transposicao
        y = y.permute(0, 3, 1, 2)
        return y
