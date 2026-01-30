import copy
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm


# -----------------------------
# Config
# -----------------------------
@dataclass
class Config:
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Data / clients
    num_clients: int = 5
    split: str = "dirichlet"  # "iid" or "dirichlet"
    dirichlet_alpha: float = 0.3  # smaller => more non-IID

    # FL
    rounds: int = 30
    fraction_fit: float = 1.0  # 1.0 => all clients, 0.4 => ~40% clients/round
    local_epochs: int = 1
    batch_size: int = 128

    # Optim
    lr: float = 1e-3  # Adam
    weight_decay: float = 0.0


CFG = Config()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# Model (small CNN for 28x28)
# -----------------------------
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)  # 28->14
        self.fc1 = nn.Linear(64 * 14 * 14, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# -----------------------------
# Train / Eval
# -----------------------------
def train_one_client(model: nn.Module, loader: DataLoader, device: str, epochs: int, lr: float, weight_decay: float):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> Tuple[float, float]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)
        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)

    return total_loss / total, correct / total


# -----------------------------
# Splitting helpers
# -----------------------------
def iid_split_indices(labels: np.ndarray, num_clients: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(labels))
    rng.shuffle(idx)
    return np.array_split(idx, num_clients)


def dirichlet_split_indices(labels: np.ndarray, num_clients: int, alpha: float, seed: int) -> List[np.ndarray]:
    """
    Classic label-skew Dirichlet split:
    For each class, distribute its indices across clients via Dirichlet(alpha).
    """
    rng = np.random.default_rng(seed)
    num_classes = int(labels.max() + 1)

    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)

        # proportions for this class over clients
        proportions = rng.dirichlet(alpha=np.full(num_clients, alpha))
        # turn proportions into counts summing to len(idx_c)
        counts = (proportions * len(idx_c)).astype(int)

        # fix rounding so sum(counts) == len(idx_c)
        diff = len(idx_c) - counts.sum()
        for i in rng.choice(num_clients, size=abs(diff), replace=True):
            counts[i] += 1 if diff > 0 else -1
        counts = np.clip(counts, 0, None)

        start = 0
        for k in range(num_clients):
            take = counts[k]
            if take > 0:
                client_indices[k].extend(idx_c[start : start + take].tolist())
            start += take

    # shuffle within each client
    for k in range(num_clients):
        rng.shuffle(client_indices[k])
    return [np.array(ci, dtype=int) for ci in client_indices]


def describe_split(labels: np.ndarray, client_splits: List[np.ndarray], num_classes: int = 10):
    print("\n=== CLIENT SPLIT SUMMARY ===")
    for i, idx in enumerate(client_splits):
        if len(idx) == 0:
            print(f"Client {i}: 0 samples")
            continue
        y = labels[idx]
        counts = np.bincount(y, minlength=num_classes)
        top = counts.argsort()[-3:][::-1]
        top_str = ", ".join([f"{t}:{counts[t]}" for t in top if counts[t] > 0])
        print(f"Client {i}: n={len(idx)} | top labels: {top_str}")


# -----------------------------
# FedAvg
# -----------------------------
def get_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def set_state(model: nn.Module, state: Dict[str, torch.Tensor]):
    model.load_state_dict(state, strict=True)


def fedavg(states: List[Dict[str, torch.Tensor]], weights: List[int]) -> Dict[str, torch.Tensor]:
    total = sum(weights)
    out = {}
    for k in states[0].keys():
        out[k] = sum((w / total) * st[k] for st, w in zip(states, weights))
    return out


# -----------------------------
# Main
# -----------------------------
def main():
    set_seed(CFG.seed)
    print("Device:", CFG.device)

    tfm = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_ds = datasets.FashionMNIST(root="./data", train=True, download=True, transform=tfm)
    test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=tfm)

    train_labels = np.array(train_ds.targets, dtype=int)

    if CFG.split == "iid":
        client_idx = iid_split_indices(train_labels, CFG.num_clients, CFG.seed)
    elif CFG.split == "dirichlet":
        client_idx = dirichlet_split_indices(train_labels, CFG.num_clients, CFG.dirichlet_alpha, CFG.seed)
    else:
        raise ValueError("CFG.split must be 'iid' or 'dirichlet'")

    describe_split(train_labels, client_idx)

    client_loaders = []
    client_sizes = []
    for idx in client_idx:
        subset = Subset(train_ds, idx.tolist())
        loader = DataLoader(subset, batch_size=CFG.batch_size, shuffle=True, num_workers=0)
        client_loaders.append(loader)
        client_sizes.append(len(subset))

    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)

    # init global model
    global_model = SmallCNN().to(CFG.device)
    global_state = get_state(global_model)

    # rounds
    for r in range(1, CFG.rounds + 1):
        # select clients (partial participation)
        m = max(1, math.ceil(CFG.fraction_fit * CFG.num_clients))
        selected = random.sample(range(CFG.num_clients), k=m)

        states = []
        weights = []
        for cid in selected:
            # local train
            local_model = SmallCNN().to(CFG.device)
            set_state(local_model, global_state)

            train_one_client(
                local_model,
                client_loaders[cid],
                device=CFG.device,
                epochs=CFG.local_epochs,
                lr=CFG.lr,
                weight_decay=CFG.weight_decay,
            )

            states.append(get_state(local_model))
            weights.append(client_sizes[cid])

        # aggregate
        global_state = fedavg(states, weights)
        set_state(global_model, global_state)

        # evaluate global
        loss, acc = evaluate(global_model, test_loader, CFG.device)
        print(f"Round {r:03d} | selected={selected} | test_loss={loss:.4f} | test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
