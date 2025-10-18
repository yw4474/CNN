# helper_lib/data_loader.py
from pathlib import Path
from typing import Literal
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DatasetName = Literal["mnist", "cifar10"]

def get_data_loader(
    data_dir: str | Path = "data",
    batch_size: int = 128,
    train: bool = True,
    dataset: DatasetName = "mnist",
    num_workers: int = 2,
):
    """
    Build and return a PyTorch DataLoader for MNIST or CIFAR-10.
    This function consolidates the notebook code (transforms -> dataset -> DataLoader)
    into a reusable helper, as required by the class activity.
    """
    data_dir = Path(data_dir)

    if dataset == "mnist":
        tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])
        ds = datasets.MNIST(root=data_dir, train=train, download=True, transform=tfm)

    elif dataset == "cifar10":
        tfm = transforms.Compose([
            transforms.ToTensor(),
            # Standard CIFAR-10 normalization; remove if you want an ultra-minimal loader
            transforms.Normalize(mean=(0.4914, 0.4822, 0.4465),
                                 std=(0.2470, 0.2435, 0.2616)),
        ])
        ds = datasets.CIFAR10(root=data_dir, train=train, download=True, transform=tfm)

    else:
        raise ValueError("dataset must be 'mnist' or 'cifar10'")

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=bool(train),   # shuffle only for training
        num_workers=num_workers,
        pin_memory=True
    )
    return loader

