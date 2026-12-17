import torch
import torch.nn as nn
import numpy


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
            nn.Linear(8, 6)
        )

    def forward(self, x):
        x = self.relu_stack(x)
        return x

class TimeSeriesGRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout, batch_first=True)
        self.linear = nn.Linear(in_features=hidden_size, out_features=output_size)

    def forward(self, x):
        out, _ = self.gru(x)
        out = self.linear(out)
        return out

class TimeSeriesLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout, batch_first=True)
        self.linear = nn.Linear(in_features=hidden_size, out_features=output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.linear(out)
        return out
    
class MLP_control(nn.Module):
    
    def __init__(self, input_features: int, output_features: int, hidden_size: int = 30):
        super().__init__()
        self.nn = nn.Sequential(
            nn.Linear(input_features, hidden_size), 
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_features)
        )

    def forward(self, x):
        return self.nn(x)