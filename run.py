import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR10


COMPARISON = ("mlp", "cnn", "shuffled_cnn")
LOSS = nn.CrossEntropyLoss()


# ----- Data and split -----

def split_indices(labels, roll):
    digits = "".join(re.findall(r"[0-9]", roll))
    if not digits:
        raise ValueError("Enter a complete roll number containing digits.")

    seed = int(digits)
    random_state = seed
    if seed >= 2**32:
        # Preserve the full seed when it exceeds sklearn's integer seed limit.
        state = np.random.SeedSequence(seed).generate_state(4)
        random_state = np.random.RandomState(state)

    return train_test_split(
        np.arange(len(labels)),
        test_size=5000,
        stratify=labels,
        random_state=random_state,
    )


class Images(Dataset):
    def __init__(self, dataset, indices, random_labels=False):
        self.dataset = dataset
        self.indices = np.asarray(indices)
        self.original = np.asarray(dataset.targets)[self.indices]
        self.assigned = self.original.copy()
        self.random_mask = np.zeros(len(indices), dtype=bool)

        if random_labels:
            rng = np.random.default_rng(912)
            selected = rng.choice(len(indices), len(indices) // 20, replace=False)
            self.random_mask[selected] = True
            self.assigned[selected] = rng.integers(0, 10, size=len(selected))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image = self.dataset.data[self.indices[index]]
        # CIFAR-10 stores H × W × C. PyTorch convolutions expect C × H × W.
        image = torch.from_numpy(image).permute(2, 0, 1)
        return (
            image,
            int(self.assigned[index]),
            int(self.original[index]),
            bool(self.random_mask[index]),
        )


def batches(dataset, batch_size, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(314),
    )


# ----- Models -----

def make_model(name):
    if name == "mlp":
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    if name == "memory":
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, 2048),
            nn.ReLU(),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, 10),
        )

    if name in ("cnn", "shuffled_cnn"):
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(2048, 336),
            nn.ReLU(),
            nn.Linear(336, 10),
        )

    raise ValueError(f"Unknown model: {name}")


def pixel_order(name, device):
    if name == "shuffled_cnn":
        generator = torch.Generator().manual_seed(73)
        return torch.randperm(32 * 32, generator=generator).to(device)
    return None


def forward(model, images, device, order):
    images = images.to(device=device, dtype=torch.float32).div_(127.5).sub_(1)
    if order is not None:
        # Use the same spatial permutation for every image and all RGB channels.
        images = images.flatten(2).index_select(2, order).reshape(-1, 3, 32, 32)
    return model(images)


# ----- Training and evaluation -----

def train_epoch(model, loader, optimizer, device, order):
    model.train()
    for images, assigned, _, _ in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = LOSS(forward(model, images, device, order), assigned.to(device))
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def evaluate(model, loader, device, order):
    model.eval()
    counts = torch.zeros(8, device=device)
    total = 0

    for images, assigned, original, random_mask in loader:
        assigned = assigned.to(device)
        original = original.to(device)
        random_mask = random_mask.to(device)

        logits = forward(model, images, device, order)
        predicted = logits.argmax(dim=1)
        correct = predicted == assigned
        clean_mask = ~random_mask

        counts += torch.stack((
            LOSS(logits, assigned) * len(assigned),
            correct.sum(),
            (correct & clean_mask).sum(),
            clean_mask.sum(),
            (correct & random_mask).sum(),
            random_mask.sum(),
            ((predicted == original) & random_mask).sum(),
            (random_mask & (assigned != original) & correct).sum(),
        ))
        total += len(assigned)

    loss, correct, clean, clean_n, random, random_n, original, changed_correct = (
        counts.tolist()
    )
    metrics = {"loss": loss / total, "accuracy": correct / total}
    if random_n:
        metrics.update(
            clean=clean / clean_n,
            random=random / random_n,
            random_original=original / random_n,
            # Uses all selected examples as the denominator.
            random_changed_correct_fraction=changed_correct / random_n,
        )
    return metrics


def fit(name, train_data, val_data, args, device):
    torch.manual_seed(314)
    model = make_model(name).to(device)
    order = pixel_order(name, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    training = batches(train_data, args.batch_size, shuffle=True)
    train_eval = batches(train_data, args.batch_size)
    val_eval = batches(val_data, args.batch_size)
    epochs = args.memory_epochs if name == "memory" else args.epochs

    folder = args.run / name
    folder.mkdir()
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{name}: {parameters:,} parameters on {device}", flush=True)

    history = []
    best_accuracy = -1.0
    best_epoch = None

    with (folder / "history.csv").open("w", newline="", encoding="utf-8") as file:
        for epoch in range(epochs + 1):
            if epoch > 0:
                train_epoch(model, training, optimizer, device, order)

            train_metrics = evaluate(model, train_eval, device, order)
            val_metrics = evaluate(model, val_eval, device, order)

            row = {"epoch": epoch}
            row.update({f"train_{key}": value for key, value in train_metrics.items()})
            row.update({f"val_{key}": value for key, value in val_metrics.items()})
            history.append(row)

            if epoch == 0:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            file.flush()

            if name != "memory" and epoch > 0 and row["val_accuracy"] > best_accuracy:
                best_accuracy = row["val_accuracy"]
                best_epoch = epoch
                torch.save(model.state_dict(), folder / "best.pt")

            message = (
                f"  epoch {epoch:3d}/{epochs} | train {row['train_accuracy']:.2%}"
                f" | validation {row['val_accuracy']:.2%}"
            )
            if name == "memory":
                message += f" | random targets {row['train_random']:.2%}"
            print(message, flush=True)

    summary = {
        "parameters": parameters,
        "epochs": epochs,
        "updates_per_epoch": len(training),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_accuracy if best_epoch is not None else None,
    }
    return history, summary


# ----- Plots and report outputs -----

def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def plot_comparison(histories, destination):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for name, color in zip(COMPARISON, ("#2763b0", "#00846f", "#b5502f")):
        rows = histories[name]
        epochs = [row["epoch"] for row in rows]
        for axis, metric in zip(axes, ("accuracy", "loss")):
            for split, style in (("train", "--"), ("val", "-")):
                values = [row[f"{split}_{metric}"] for row in rows]
                axis.plot(epochs, values, style, color=color, label=f"{name} {split}")
            axis.set(xlabel="Epoch", ylabel=metric.capitalize())
            axis.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(destination / "comparison.png", dpi=180)
    plt.close(fig)


def first_sustained_crossing(history, metric):
    # Return the start of the first three consecutive measurements at or above 20%.
    for index in range(len(history) - 2):
        window = history[index:index + 3]
        if all(row[metric] >= 0.20 for row in window):
            return history[index]
    return None


def plot_memory(history, destination):
    fig, axis = plt.subplots(figsize=(9, 5))
    epochs = [row["epoch"] for row in history]

    for metric, label in (
        ("train_clean", "Untouched training examples, true labels"),
        ("val_accuracy", "Clean validation"),
        ("train_random", "Selected examples, assigned random labels"),
        ("train_random_original", "Selected examples, original labels"),
    ):
        axis.plot(epochs, [row[metric] for row in history], label=label)

    axis.axhline(0.10, color="gray", linestyle=":", label="10-class chance")
    axis.set(xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.02))
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(destination / "memorisation.png", dpi=180)
    plt.close(fig)

    save_json(destination / "timeline.json", {
        "initial": history[0],
        "validation_crossing": first_sustained_crossing(history, "val_accuracy"),
        "random_target_crossing": first_sustained_crossing(history, "train_random"),
        "peak_validation": max(history, key=lambda row: row["val_accuracy"]),
        "final": history[-1],
    })


def train(args, device):
    dataset = CIFAR10(root=args.data, train=True, download=True)
    train_idx, val_idx = split_indices(dataset.targets, args.roll)

    args.run.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.run / "split.npz", train=train_idx, val=val_idx)

    memory = args.mode == "memory"
    train_data = Images(dataset, train_idx, random_labels=memory)
    val_data = Images(dataset, val_idx)
    names = ("memory",) if memory else COMPARISON

    if memory:
        mask = train_data.random_mask
        np.savez_compressed(
            args.run / "random_labels.npz",
            indices=train_idx[mask],
            assigned=train_data.assigned[mask],
            original=train_data.original[mask],
        )

    histories = {}
    summaries = {}
    for name in names:
        histories[name], summaries[name] = fit(name, train_data, val_data, args, device)

    if memory:
        plot_memory(histories["memory"], args.run)
    else:
        plot_comparison(histories, args.run)

    save_json(args.run / "summary.json", {
        "device": str(device),
        "batch_size": args.batch_size,
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "models": summaries,
    })


def test(args, device):
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    if set(summary["models"]) != set(COMPARISON):
        raise ValueError("Pass the completed comparison directory to test mode.")

    dataset = CIFAR10(root=args.data, train=False, download=True)
    loader = batches(Images(dataset, np.arange(len(dataset))), args.batch_size)
    results = {}

    for name in COMPARISON:
        model = make_model(name).to(device)
        weights = torch.load(
            args.run / name / "best.pt", map_location=device, weights_only=True
        )
        model.load_state_dict(weights)
        metrics = evaluate(model, loader, device, pixel_order(name, device))
        results[name] = summary["models"][name] | {"test_accuracy": metrics["accuracy"]}
        print(f"{name}: {metrics['accuracy']:.2%} official test accuracy")

    save_json(args.run / "test_results.json", results)


def choose_device(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("compare", "memory", "test"))
    parser.add_argument("--roll", help="Your complete roll number")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--memory-epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args()

    if min(args.epochs, args.memory_epochs, args.batch_size) < 1:
        parser.error("Epoch counts and batch size must be positive.")
    if args.mode != "test" and not re.search(r"[0-9]", args.roll or ""):
        parser.error("Training requires --roll with your complete roll number.")

    device = choose_device(args.device)
    if args.mode == "test":
        test(args, device)
    else:
        train(args, device)


if __name__ == "__main__":
    main()