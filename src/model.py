import torch
from torch import nn


def sigmoid(z):
    return 1.0 / (1.0 + torch.exp(-z))


class LinearClassifier(nn.Module):
    def __init__(self, n_features, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(
            torch.randn(n_features, 1, generator=generator) * 0.01
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, X):
        scores = X @ self.weight + self.bias
        return sigmoid(scores)


def bce_loss(y_pred, y_true, eps=1e-7):
    p = torch.clamp(y_pred, eps, 1.0 - eps)
    losses = -(y_true * torch.log(p) + (1.0 - y_true) * torch.log(1.0 - p))
    return losses.mean()
