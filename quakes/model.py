"""Conv1D -> BiLSTM -> attention -> dense."""

import torch
from torch import nn


class Attention(nn.Module):
    """s_t = tanh(W h_t + b),  a_t = softmax(s_t),  output = sum(a_t h_t)"""

    def __init__(self, size):
        super().__init__()
        self.score = nn.Linear(size, 1)

    def forward(self, h):
        weights = torch.softmax(torch.tanh(self.score(h)), dim=1)
        return (weights * h).sum(dim=1), weights.squeeze(-1)


class QuakeNet(nn.Module):
    def __init__(self, filters=32, hidden=32, dropout=0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, filters, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Dropout(dropout))
        self.sequence = nn.LSTM(filters, hidden, batch_first=True, bidirectional=True)
        self.attention = Attention(2 * hidden)
        self.output = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 1))

    def forward(self, x):  # x: (batch, months)
        h = self.features(x.unsqueeze(1)).transpose(1, 2)
        h, _ = self.sequence(h)
        context, _ = self.attention(h)
        return self.output(context).squeeze(-1)
