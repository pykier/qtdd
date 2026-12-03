from __future__ import annotations

import torch
from torch import nn

from .diffusion import ResidualTCNBlock


class StudentEncoder(nn.Module):
    def __init__(self, channels, hidden=96, feature_dim=32):
        super().__init__()
        self.input = nn.Conv1d(channels, hidden, 1)
        self.condition = nn.Sequential(nn.Linear(2, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList(
            ResidualTCNBlock(hidden, hidden, dilation=2**i) for i in range(4)
        )
        self.output = nn.Sequential(
            nn.GroupNorm(8, hidden), nn.SiLU(), nn.Conv1d(hidden, feature_dim, 1),
        )

    def forward(self, rate, scores):
        hidden = self.input(rate.transpose(1, 2))
        condition = self.condition(scores)
        for block in self.blocks:
            hidden = block(hidden, condition)
        return self.output(hidden).transpose(1, 2)


class TeacherProjection(nn.Module):
    def __init__(self, teacher_dim=176, feature_dim=32, seed=123):
        super().__init__()
        random = torch.Generator().manual_seed(seed)
        matrix = torch.randn(teacher_dim, feature_dim, generator=random) / teacher_dim**0.5
        self.register_buffer("matrix", matrix)

    def forward(self, teacher):
        return teacher.transpose(1, 2) @ self.matrix


class DiffusionGuidedLSTM(nn.Module):
    """Decode position from observed log firing rates and calibration scores."""

    def __init__(self, channels=512, feature_dim=32, student_hidden=96, lstm_hidden=160):
        super().__init__()
        self.student = StudentEncoder(channels, student_hidden, feature_dim)
        self.student_projection = nn.Linear(feature_dim, feature_dim)
        self.gate = nn.Sequential(nn.Linear(2, feature_dim), nn.Sigmoid())
        self.lstm = nn.LSTM(channels + feature_dim + 2, lstm_hidden, batch_first=True)
        self.film = nn.Sequential(
            nn.Linear(2, 2 * lstm_hidden), nn.SiLU(), nn.Linear(2 * lstm_hidden, 2 * lstm_hidden),
        )
        self.head = nn.Sequential(nn.Linear(lstm_hidden, lstm_hidden), nn.SiLU(), nn.Linear(lstm_hidden, 2))

    def forward(self, observed_log_rate, scores, *, return_features=False):
        student = self.student(observed_log_rate, scores)
        gated = student * self.gate(scores)[:, None, :]
        timewise_scores = scores[:, None, :].expand(-1, student.shape[1], -1)
        decoder_input = torch.cat((observed_log_rate, gated, timewise_scores), dim=-1)
        hidden, _ = self.lstm(decoder_input)
        gamma, beta = self.film(scores).chunk(2, dim=-1)
        position = self.head(hidden * (1 + gamma[:, None, :]) + beta[:, None, :])
        if return_features:
            return position, self.student_projection(student)
        return position
