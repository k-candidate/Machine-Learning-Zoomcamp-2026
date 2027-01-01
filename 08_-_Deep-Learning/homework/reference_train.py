from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Fixed hyperparameters and ImageNet channel statistics for reproducible CPU runs
SEED = 42
BATCH_SIZE = 20
EPOCHS_PER_PHASE = 10
NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)


# Lock random seeds across Python, NumPy, and PyTorch so batch shuffling and weight init never vary
def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 3x3 conv shrinks 200x200 -> 198x198; 2x2 max pool halves 198x198 -> 99x99
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2)
        # Flattened 32 channels * 99 * 99 features into 64 hidden units, then 1 raw logit
        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    # Return raw logits without sigmoid so BCEWithLogitsLoss handles stability internally
    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = nn.functional.relu(self.hidden(x))
        return self.output(x)


# Deterministic resize + normalization used for baseline training and all evaluation runs
def evaluation_transform():
    return transforms.Compose([
        transforms.Resize(
            (200, 200),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.ToTensor(),
        NORMALIZE,
    ])


# Apply random rotation, crop, and flip on the fly before converting to normalized tensors
def augmented_train_transform():
    return transforms.Compose([
        transforms.Resize(
            (200, 200),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.RandomRotation(
            50,
            interpolation=transforms.InterpolationMode.NEAREST,
        ),
        transforms.RandomResizedCrop(
            200,
            scale=(0.9, 1.0),
            ratio=(0.9, 1.1),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        NORMALIZE,
    ])


# num_workers=0 keeps loading single-threaded; seeded generator fixes shuffle order
def make_loader(dataset, *, shuffle: bool, seed: int | None = None):
    options = {
        "batch_size": BATCH_SIZE,
        "shuffle": shuffle,
        "num_workers": 0,
    }
    if seed is not None:
        options["generator"] = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, **options)


def evaluate(model, loader, criterion, device):
    # Disable gradient tracking and switch layers to evaluation mode
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            # Convert integer class labels [B] to float column tensors [B, 1] matching logit shape
            labels = labels.float().unsqueeze(1)
            logits = model(images)
            loss = criterion(logits, labels)
            # Weight batch mean loss by batch size so final division averages over total images
            loss_sum += loss.item() * images.size(0)
            correct += ((torch.sigmoid(logits) >= 0.5) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, correct / total


def train_phase(model, loader, evaluation_loader, criterion, optimizer, device):
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "evaluation_loss": [],
        "evaluation_accuracy": [],
    }
    for _ in range(EPOCHS_PER_PHASE):
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            # Convert integer class labels [B] to float column tensors [B, 1] matching logit shape
            labels = labels.float().unsqueeze(1)
            # Clear old gradients, run forward pass, backpropagate error, and update weights
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            # Weight batch mean loss by batch size so final division averages over total images
            loss_sum += loss.item() * images.size(0)
            correct += ((torch.sigmoid(logits) >= 0.5) == labels).sum().item()
            total += labels.size(0)

        evaluation_loss, evaluation_accuracy = evaluate(
            model,
            evaluation_loader,
            criterion,
            device,
        )
        history["train_loss"].append(loss_sum / total)
        history["train_accuracy"].append(correct / total)
        history["evaluation_loss"].append(evaluation_loss)
        history["evaluation_accuracy"].append(evaluation_accuracy)
    return history


def run(data_dir: Path, output_dir: Path) -> None:
    seed_everything()
    # Limit CPU threads to 2 for consistent cross-machine runtime behavior
    torch.set_num_threads(2)
    device = torch.device("cpu")
    train_dir = data_dir / "train"
    evaluation_dir = data_dir / "test"

    baseline_dataset = datasets.ImageFolder(train_dir, transform=evaluation_transform())
    evaluation_dataset = datasets.ImageFolder(
        evaluation_dir,
        transform=evaluation_transform(),
    )
    # Verify exact split counts (800 train, 201 test) and alphabetical class index mapping
    if len(baseline_dataset) != 800 or len(evaluation_dataset) != 201:
        raise ValueError(
            "unexpected ImageFolder counts; verify the archive against "
            "dataset_manifest.json"
        )
    if baseline_dataset.class_to_idx != {"curly": 0, "straight": 1}:
        raise ValueError(f"unexpected class mapping: {baseline_dataset.class_to_idx}")

    evaluation_loader = make_loader(evaluation_dataset, shuffle=False)
    model = HairModel().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)

    baseline = train_phase(
        model,
        make_loader(baseline_dataset, shuffle=True, seed=SEED),
        evaluation_loader,
        criterion,
        optimizer,
        device,
    )
    augmented_dataset = datasets.ImageFolder(
        train_dir,
        transform=augmented_train_transform(),
    )
    # Continue training the same model and optimizer on augmented data with a new shuffle seed
    augmented = train_phase(
        model,
        make_loader(augmented_dataset, shuffle=True, seed=SEED + 1),
        evaluation_loader,
        criterion,
        optimizer,
        device,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "history_baseline.json").write_text(
        json.dumps(baseline, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "history_augmented.json").write_text(
        json.dumps(augmented, indent=2) + "\n",
        encoding="utf-8",
    )
    # Compute final homework metrics (median, population std with ddof=0, and evaluation means)
    summary = {
        "output_dir": str(output_dir),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "baseline_median_train_accuracy": statistics.median(
            baseline["train_accuracy"]
        ),
        "baseline_train_loss_std_population": float(
            np.std(baseline["train_loss"], ddof=0)
        ),
        "augmented_mean_evaluation_loss": statistics.mean(
            augmented["evaluation_loss"]
        ),
        "augmented_last_five_evaluation_accuracy": statistics.mean(
            augmented["evaluation_accuracy"][-5:]
        ),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/reference"))
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)