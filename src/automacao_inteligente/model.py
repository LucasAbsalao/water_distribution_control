import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_features: int, output_features: int):
        super().__init__()
        self.relu_stack = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, output_features),
        )

    def forward(self, x):
        return self.relu_stack(x)


class TimeSeriesGRU(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        output_size: int,
        dropout: float = 0.3,
        last_only: bool = True,
    ):
        super().__init__()
        self.last_only = last_only
        rnn_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=rnn_dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(in_features=hidden_size, out_features=output_size)

    def forward(self, x):
        out, _ = self.gru(x)
        if self.last_only:
            out = out[:, -1, :]
        out = self.dropout(out)
        return self.linear(out)


class TimeSeriesLSTM(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        output_size: int,
        dropout: float = 0.3,
        last_only: bool = True,
    ):
        super().__init__()
        self.last_only = last_only
        rnn_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=rnn_dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(in_features=hidden_size, out_features=output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        if self.last_only:
            out = out[:, -1, :]
        out = self.dropout(out)
        return self.linear(out)


class MLP_control(nn.Module):
    def __init__(self, input_features: int, output_features: int, hidden_size: int = 30):
        super().__init__()
        self.nn = nn.Sequential(
            nn.Linear(input_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_features),
        )

    def forward(self, x):
        return self.nn(x)
