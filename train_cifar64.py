# train_cifar64.py
from helper_lib.utils import set_seed, get_device, save_model
from helper_lib.model import get_model
from helper_lib.trainer import train_model
from helper_lib.evaluator import evaluate_model
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn, torch.optim as optim
from pathlib import Path

def get_cifar64_loaders(data_dir="data", bs=128):
    tf = transforms.Compose([
        transforms.Resize((64,64)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),(0.2470,0.2435,0.2616)),
    ])
    train_ds = datasets.CIFAR10(root=data_dir, train=True,  download=True, transform=tf)
    test_ds  = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=tf)
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True,  num_workers=2, pin_memory=True)
    test_dl  = DataLoader(test_ds,  batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
    return train_dl, test_dl

def main():
    set_seed(42)
    device = get_device()
    print("Device:", device)

    train_loader, test_loader = get_cifar64_loaders()

    model = get_model("speccnn")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # ↑ CPU can be slow — start with epochs=2 to 5
    model = train_model(model, train_loader, criterion, optimizer, device=device, epochs=2)
    metrics = evaluate_model(model, test_loader, criterion, device=device)
    print(f"[test] loss={metrics['loss']:.4f}  acc={metrics['acc']:.4f}")

    Path("weights").mkdir(exist_ok=True)
    save_model(model, "weights/speccnn_cifar10.pt")
    print("Saved weights -> weights/speccnn_cifar10.pt")
if __name__ == "__main__":
    main()
