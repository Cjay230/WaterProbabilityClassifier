import torch

from .model import LinearClassifier, bce_loss


def train(X, y, n_features, lr=0.1, epochs=2000, seed=0, verbose=True):
    model = LinearClassifier(n_features=n_features, seed=seed)
    history = []

    for epoch in range(epochs):
        y_pred = model(X)
        loss = bce_loss(y_pred, y)
        loss.backward()
        with torch.no_grad():
            for param in model.parameters():
                param -= lr * param.grad
                param.grad.zero_()

        history.append(loss.item())
        if verbose and (epoch % 200 == 0 or epoch == epochs - 1):
            print(f"epoch {epoch:5d} | train BCE loss {loss.item():.5f}")

    return model, history
