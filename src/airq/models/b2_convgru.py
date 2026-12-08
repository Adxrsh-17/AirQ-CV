"""Compact S5P-only ConvGRU baseline."""

import torch
import torch.nn.functional as F
from torch import nn


class ConvGRUCell(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        merged = input_channels + hidden_channels
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv2d(merged, 2 * hidden_channels, kernel_size, padding=padding)
        self.candidate = nn.Conv2d(merged, hidden_channels, kernel_size, padding=padding)

    def forward(self, x, h):
        if h is None:
            h = torch.zeros(
                x.shape[0],
                self.hidden_channels,
                x.shape[-2],
                x.shape[-1],
                device=x.device,
                dtype=x.dtype,
            )
        merged = torch.cat([x, h], dim=1)
        update, reset = torch.sigmoid(self.gates(merged)).chunk(2, dim=1)
        candidate_input = torch.cat([x, reset * h], dim=1)
        candidate = torch.tanh(self.candidate(candidate_input))
        return (1 - update) * h + update * candidate


class BaselineConvGRU(nn.Module):
    def __init__(
        self,
        input_channels=9,
        hidden_size=32,
        num_layers=2,
        output_channels=3,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        cells = []
        for layer in range(num_layers):
            layer_input = input_channels if layer == 0 else hidden_size
            cells.append(ConvGRUCell(layer_input, hidden_size))
        self.cells = nn.ModuleList(cells)
        self.head = nn.Conv2d(hidden_size, output_channels, kernel_size=1)

    def forward(self, x):
        if x.ndim != 5:
            raise ValueError("Expected [batch, time, channels, height, width]")
        states = [None] * len(self.cells)
        for step in range(x.shape[1]):
            layer_input = x[:, step]
            for layer, cell in enumerate(self.cells):
                states[layer] = cell(layer_input, states[layer])
                layer_input = states[layer]
        return self.head(states[-1])


def masked_smooth_l1(prediction, target, mask, beta=1.0):
    mask = mask.to(dtype=prediction.dtype)
    denominator = mask.sum()
    if denominator.item() <= 0:
        raise ValueError("Masked loss received no valid target cells")
    loss = F.smooth_l1_loss(prediction, target, reduction="none", beta=beta)
    return (loss * mask).sum() / denominator
