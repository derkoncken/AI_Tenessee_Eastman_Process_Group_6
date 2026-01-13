import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Tuple
import matplotlib.pyplot as plt
import seaborn as sns



def train(model, train_loader, epochs: int, lr: float, device: str):
    """
    Train the neural network model using the provided data loader.

    Args:
        model: The neural network model to train.
        train_loader: DataLoader for the training data.
        epochs (int): Number of epochs to train the model.
        lr (float): Learning rate for the optimizer.
        device (str): Device to train the model on (e.g., 'cuda' or 'cpu').

    Returns:
        The trained model.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()
    model.to(device)

    train_losses = []

    print("Starting training")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        n_samples = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            batch_size = X_batch.size(0)
            running_loss += loss.item() * batch_size
            n_samples += batch_size

        epoch_loss = running_loss / max(n_samples, 1)
        train_losses.append(epoch_loss)

        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {epoch_loss:.6f}")

    print("Training complete\n")

    return model, train_losses



