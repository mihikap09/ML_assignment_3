import argparse
import csv
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10


CONDITIONS = ("clean", "pixel", "block")
MODELS = ("mlp", "cnn")
SEED = 314
LR = 0.001


def make_model(name):
    if name == "mlp":
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(2048, 336), nn.ReLU(), nn.Linear(336, 10),
    )


def split_indices(labels, roll):
    digits = "".join(re.findall(r"[0-9]", roll))
    if not digits:
        raise ValueError("Pass your complete roll number with --roll.")

    seed = int(digits)
    random_state = seed
    if seed >= 2**32:
        state = np.random.SeedSequence(seed).generate_state(4)
        random_state = np.random.RandomState(state)

    return train_test_split(
        np.arange(len(labels)),
        test_size=5000,
        stratify=labels,
        random_state=random_state,
    )


def spatial_order(condition):
    generator = torch.Generator().manual_seed(73)
    grid = torch.arange(1024).reshape(32, 32)

    if condition == "clean":
        return grid.flatten()
    if condition == "pixel":
        return torch.randperm(1024, generator=generator)

    # Split into 16 blocks, permute the blocks, and rebuild the 32×32 grid.
    blocks = grid.reshape(4, 8, 4, 8).permute(0, 2, 1, 3)
    blocks = blocks.reshape(16, 8, 8)
    blocks = blocks[torch.randperm(16, generator=generator)]
    return blocks.reshape(4, 4, 8, 8).permute(0, 2, 1, 3).reshape(1024)


class Images(torch.utils.data.Dataset):
    def __init__(self, dataset, indices):
        self.images = dataset.data
        self.labels = dataset.targets
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = int(self.indices[i])
        image = torch.from_numpy(self.images[index]).permute(2, 0, 1)
        return image, self.labels[index]


def make_loader(dataset, batch_size, device, epoch=None):
    generator = torch.Generator().manual_seed(SEED + (epoch or 0))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=epoch is not None,
        generator=generator,
        pin_memory=device.type == "cuda",
    )


def prepare(images, order, device):
    images = images.to(device, non_blocking=True)
    images = images.flatten(2).index_select(2, order).reshape(-1, 3, 32, 32)
    return images.float().div_(127.5).sub_(1)


@torch.inference_mode()
def evaluate(model, loader, order, device, collect_confidence=False):
    model.eval()
    total = 0
    correct_count = torch.zeros((), dtype=torch.long, device=device)
    loss_sum = torch.zeros((), device=device)
    predictions, targets, confidences = [], [], []

    for images, labels in loader:
        labels = labels.to(device, non_blocking=True)
        logits = model(prepare(images, order, device))
        predicted = logits.argmax(dim=1)
        correct_count += (predicted == labels).sum()
        loss_sum += F.cross_entropy(logits, labels, reduction="sum")
        total += len(labels)

        if collect_confidence:
            predictions.extend(predicted.cpu().tolist())
            targets.extend(labels.cpu().tolist())
            confidences.extend(logits.softmax(dim=1).amax(dim=1).cpu().tolist())

    result = {
        "accuracy": correct_count.item() / total,
        "cross_entropy": loss_sum.item() / total,
    }
    if collect_confidence:
        result.update(
            predicted=np.asarray(predictions),
            target=np.asarray(targets),
            confidence=np.asarray(confidences),
        )
    return result


def atomic_save(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(condition, name, args, train_set, val_set, device):
    folder = args.out / condition / name
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "checkpoint.pt"
    order_cpu = spatial_order(condition)
    order = order_cpu.to(device)

    torch.manual_seed(SEED)
    model = make_model(name)

    if name == "mlp":
        # Align initial weights to the original pixel coordinates.
        # The shuffled MLP then starts with the same function as the clean MLP.
        with torch.no_grad():
            weights = model[1].weight
            weights.copy_(
                weights.reshape(256, 3, 1024)
                .index_select(2, order_cpu)
                .reshape_as(weights)
            )

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history = []
    best_weights = None
    best_accuracy = -1.0
    best_epoch = 0

    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        best_weights = saved["best_weights"]
        best_accuracy = saved["best_accuracy"]
        best_epoch = saved["best_epoch"]
        print(
            f"{condition}/{name}: {len(history)} completed epochs found",
            flush=True,
        )

    val_loader = make_loader(val_set, args.batch_size, device)

    for epoch in range(len(history) + 1, args.epochs + 1):
        model.train()
        loader = make_loader(train_set, args.batch_size, device, epoch)
        online_loss = torch.zeros((), device=device)

        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            inputs = prepare(images, order, device)
            labels = labels.to(device, non_blocking=True)
            loss = F.cross_entropy(model(inputs), labels)
            loss.backward()
            optimizer.step()
            online_loss += loss.detach() * len(labels)

        val = evaluate(model, val_loader, order, device)
        history.append({
            "epoch": epoch,
            "train_loss": online_loss.item() / len(train_set),
            "val_loss": val["cross_entropy"],
            "val_accuracy": val["accuracy"],
        })

        if val["accuracy"] > best_accuracy:
            best_accuracy = val["accuracy"]
            best_epoch = epoch
            best_weights = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        atomic_save(checkpoint, {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "best_weights": best_weights,
            "best_accuracy": best_accuracy,
            "best_epoch": best_epoch,
        })
        print(
            f"{condition}/{name} | {epoch}/{args.epochs} "
            f"| validation {val['accuracy']:.2%}",
            flush=True,
        )

    write_csv(folder / "history.csv", history)
    return {
        "condition": condition,
        "model": name,
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_accuracy,
    }


def train(args, device):
    dataset = CIFAR10(args.data, train=True, download=True)
    train_idx, val_idx = split_indices(dataset.targets, args.roll)
    args.out.mkdir(parents=True, exist_ok=True)

    # Guard against accidentally resuming with a different split or budget.
    config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": LR,
    }
    config_path = args.out / "config.json"
    split_path = args.out / "split.npz"

    if split_path.exists():
        with np.load(split_path) as old:
            if not (
                np.array_equal(old["train"], train_idx)
                and np.array_equal(old["val"], val_idx)
            ):
                raise ValueError("This output folder uses a different roll-number split.")
    else:
        np.savez_compressed(split_path, train=train_idx, val=val_idx)

    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError("Use a fresh output folder for a different training budget.")
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    train_set = Images(dataset, train_idx)
    val_set = Images(dataset, val_idx)
    rows = [
        fit(condition, name, args, train_set, val_set, device)
        for condition in CONDITIONS
        for name in MODELS
    ]
    write_csv(args.out / "validation_summary.csv", rows)


def mean_or_blank(values):
    return float(values.mean()) if values.size else ""


def test(args, device):
    config = json.loads((args.out / "config.json").read_text(encoding="utf-8"))
    paths = {
        (condition, name): args.out / condition / name / "checkpoint.pt"
        for condition in CONDITIONS
        for name in MODELS
    }

    for path in paths.values():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if len(saved["history"]) != config["epochs"]:
            raise ValueError(f"Training is incomplete for {path.parent}.")

    dataset = CIFAR10(args.data, train=False, download=True)
    test_set = Images(dataset, np.arange(len(dataset)))
    loader = make_loader(test_set, args.batch_size, device)
    rows, per_class_rows = [], []

    for (condition, name), path in paths.items():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = make_model(name).to(device)
        model.load_state_dict(saved["best_weights"])

        result = evaluate(
            model, loader, spatial_order(condition).to(device), device,
            collect_confidence=True,
        )
        truth = result["target"]
        predicted = result["predicted"]
        confidence = result["confidence"]
        correct = predicted == truth

        matrix = np.bincount(10 * truth + predicted, minlength=100).reshape(10, 10)
        np.savetxt(path.parent / "confusion.csv", matrix, fmt="%d", delimiter=",")

        row = {
            "condition": condition,
            "model": name,
            "parameters": sum(p.numel() for p in model.parameters()),
            "best_epoch": saved["best_epoch"],
            "best_val_accuracy": saved["best_accuracy"],
            "test_accuracy": result["accuracy"],
            "test_cross_entropy": result["cross_entropy"],
            "mean_confidence_correct": mean_or_blank(confidence[correct]),
            "mean_confidence_wrong": mean_or_blank(confidence[~correct]),
            "fraction_wrong_with_confidence_ge_0_90": mean_or_blank(
                confidence[~correct] >= 0.90
            ),
        }
        rows.append(row)

        for label, class_name in enumerate(dataset.classes):
            mask = truth == label
            errors = matrix[label].copy()
            errors[label] = 0
            per_class_rows.append({
                "condition": condition,
                "model": name,
                "class": class_name,
                "error_rate": float((~correct[mask]).mean()),
                "most_common_wrong_prediction": (
                    dataset.classes[int(errors.argmax())] if errors.sum() else ""
                ),
                "mean_confidence_wrong": mean_or_blank(confidence[mask & ~correct]),
            })

        print(f"{condition:5s} / {name}: {result['accuracy']:.2%}", flush=True)

    write_csv(args.out / "test_results.csv", rows)
    write_csv(args.out / "class_errors.csv", per_class_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "test"))
    parser.add_argument("--roll")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", type=Path, default=Path("runs/q2"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()

    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive.")
    if args.mode == "train" and not args.roll:
        parser.error("Training requires --roll.")
    if args.require_gpu and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select a GPU runtime and try again.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}", flush=True)

    if args.mode == "train":
        train(args, device)
    else:
        test(args, device)


if __name__ == "__main__":
    main()