# helper_lib/trainer.py
from __future__ import annotations
import torch
import torch.nn as nn
from torch.optim import Optimizer
from tqdm import tqdm

def train_model(
    model: nn.Module,
    train_loader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: str = "cpu",
    epochs: int = 2
) -> nn.Module:
    model.to(device)
    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {ep}/{epochs}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        avg = running / len(train_loader.dataset)
        print(f"[train] epoch={ep} loss={avg:.4f}")
    return model
