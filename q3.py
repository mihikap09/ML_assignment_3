import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torchvision.datasets import CIFAR10

from q2 import Images, atomic_save, make_loader, make_model, split_indices


WIDTHS = (32, 128, 512)
SIGMA = 0.20
LR = 0.001
SEED = 314


class Autoencoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, width),
        )
        self.decoder = nn.Sequential(
            nn.Linear(width, 128 * 4 * 4), nn.ReLU(),
            nn.Unflatten(1, (128, 4, 4)),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def as_pixels(images, device):
    return images.to(device, non_blocking=True).float().div_(255)


def noisy_pixels(clean, generator):
    # Generate on CPU so the noise seed works the same on CPU and CUDA.
    noise = torch.randn(clean.shape, generator=generator)
    return (clean + SIGMA * noise.to(clean.device)).clamp(0, 1)


def noise_generator(seed):
    return torch.Generator().manual_seed(seed)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def reconstruction_mse(model, loader, device, denoise=False):
    model.eval()
    total_error = torch.zeros((), device=device)
    pixel_count = 0
    generator = noise_generator(8000)

    for images, _ in loader:
        clean = as_pixels(images, device)
        inputs = noisy_pixels(clean, generator) if denoise else clean
        total_error += F.mse_loss(model(inputs), clean, reduction="sum")
        pixel_count += clean.numel()

    return total_error.item() / pixel_count


def fit_autoencoder(name, width, train_set, val_set, args, device, denoise=False):
    folder = args.out / name
    folder.mkdir(exist_ok=True)
    checkpoint = folder / "checkpoint.pt"

    torch.manual_seed(SEED)
    model = Autoencoder(width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history = []
    best_mse = float("inf")
    best_epoch = None
    best_weights = None

    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best_mse = state["best_mse"]
        best_epoch = state["best_epoch"]
        best_weights = state["best_weights"]
        print(f"{name}: resuming after epoch {len(history)}", flush=True)

    val_loader = make_loader(val_set, args.batch_size, device)

    for epoch in range(len(history) + 1, args.epochs + 1):
        model.train()
        loader = make_loader(train_set, args.batch_size, device, epoch=epoch)
        generator = noise_generator(2000 + epoch)
        train_error = torch.zeros((), device=device)
        pixel_count = 0

        for images, _ in loader:
            # The reconstruction objective uses pixels only.
            clean = as_pixels(images, device)
            inputs = noisy_pixels(clean, generator) if denoise else clean

            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(inputs), clean)
            loss.backward()
            optimizer.step()

            train_error += loss.detach() * clean.numel()
            pixel_count += clean.numel()

        val_mse = reconstruction_mse(model, val_loader, device, denoise)
        history.append({
            "epoch": epoch,
            "train_mse": train_error.item() / pixel_count,
            "val_mse": val_mse,
        })

        if val_mse < best_mse:
            best_mse = val_mse
            best_epoch = epoch
            best_weights = {
                key: tensor.detach().cpu().clone()
                for key, tensor in model.state_dict().items()
            }

        atomic_save(checkpoint, {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "best_mse": best_mse,
            "best_epoch": best_epoch,
            "best_weights": best_weights,
        })
        print(f"{name} | {epoch}/{args.epochs} | val MSE {val_mse:.6f}", flush=True)

    write_csv(folder / "history.csv", history)
    return {
        "model": name,
        "bottleneck": width,
        "parameters": count_parameters(model),
        "best_epoch": best_epoch,
        "best_val_mse": best_mse,
    }


def load_autoencoder(out, name, width, device):
    checkpoint = out / name / "checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Autoencoder(width).to(device)
    model.load_state_dict(state["best_weights"])
    model.eval().requires_grad_(False)
    return model


@torch.inference_mode()
def extract_features(model, loader, device):
    features, labels = [], []
    pixel_error = torch.zeros((), device=device)
    pixel_count = 0

    for images, target in loader:
        clean = as_pixels(images, device)
        latent = model.encoder(clean)
        features.append(latent.cpu().numpy())
        labels.append(target.numpy())
        pixel_error += F.mse_loss(model.decoder(latent), clean, reduction="sum")
        pixel_count += clean.numel()

    return (
        np.concatenate(features),
        np.concatenate(labels),
        pixel_error.item() / pixel_count,
    )


@torch.inference_mode()
def evaluate_denoising(cnn, clean_ae, denoiser, loader, device):
    names = ("clean", "noisy", "clean_ae_on_noisy", "denoiser_on_noisy")
    correct = torch.zeros(len(names), dtype=torch.long, device=device)
    squared_errors = torch.zeros(len(names), device=device)
    examples = 0
    pixels = 0
    generator = noise_generator(9000)

    for images, labels in loader:
        clean = as_pixels(images, device)
        noisy = noisy_pixels(clean, generator)
        labels = labels.to(device, non_blocking=True)
        variants = (clean, noisy, clean_ae(noisy), denoiser(noisy))

        for i, variant in enumerate(variants):
            # Q2's CNN expects [−1, 1]. Autoencoders operate in [0, 1].
            predicted = cnn(variant * 2 - 1).argmax(dim=1)
            correct[i] += (predicted == labels).sum()
            squared_errors[i] += F.mse_loss(variant, clean, reduction="sum")

        examples += len(labels)
        pixels += clean.numel()

    return [
        {
            "input": name,
            "test_accuracy": hits / examples,
            "test_pixel_mse_to_clean": error / pixels,
        }
        for name, hits, error in zip(names, correct.tolist(), squared_errors.tolist())
    ]


def make_train_and_val(args):
    dataset = CIFAR10(args.data, train=True, download=True)
    train_idx, val_idx = split_indices(dataset.targets, args.roll)

    with np.load(args.q2 / "split.npz") as q2_split:
        same_split = (
            np.array_equal(train_idx, q2_split["train"])
            and np.array_equal(val_idx, q2_split["val"])
        )
    if not same_split:
        raise ValueError("The roll-number split differs from the saved Q2 split.")

    return Images(dataset, train_idx), Images(dataset, val_idx)


def train(args, device):
    train_set, val_set = make_train_and_val(args)
    args.out.mkdir(parents=True, exist_ok=True)

    config = {
        "roll": args.roll,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "widths": list(WIDTHS),
        "learning_rate": LR,
        "noise_sigma": SIGMA,
    }
    config_path = args.out / "config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError("Use a fresh output folder when changing training settings.")
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    rows = [
        fit_autoencoder(f"clean_{width}", width, train_set, val_set, args, device)
        for width in WIDTHS
    ]
    chosen = min(rows, key=lambda row: row["best_val_mse"])
    print(f"Selected bottleneck: {chosen['bottleneck']} by validation MSE", flush=True)

    denoiser = fit_autoencoder(
        "denoiser", chosen["bottleneck"], train_set, val_set, args, device,
        denoise=True,
    )
    write_csv(args.out / "validation_summary.csv", rows + [denoiser])
    (args.out / "selection.json").write_text(
        json.dumps(chosen, indent=2), encoding="utf-8"
    )


def test(args, device):
    chosen = json.loads((args.out / "selection.json").read_text(encoding="utf-8"))
    config = json.loads((args.out / "config.json").read_text(encoding="utf-8"))
    args.roll = config["roll"]
    train_set, _ = make_train_and_val(args)
    train_loader = make_loader(train_set, args.batch_size, device)

    classifier_state = torch.load(
        args.q2 / "clean" / "cnn" / "checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    cnn = make_model("cnn").to(device)
    cnn.load_state_dict(classifier_state["best_weights"])
    cnn.eval().requires_grad_(False)

    # Fit probes using training representations and labels before loading test data.
    models = {}
    probes = {}
    for width in WIDTHS:
        model = load_autoencoder(args.out, f"clean_{width}", width, device)
        features, labels, _ = extract_features(model, train_loader, device)
        probe = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000),
        )
        probe.fit(features, labels)
        models[width] = model
        probes[width] = probe
        print(f"Fitted frozen linear probe for bottleneck {width}", flush=True)

    dataset = CIFAR10(args.data, train=False, download=True)
    test_set = Images(dataset, np.arange(len(dataset)))
    test_loader = make_loader(test_set, args.batch_size, device)

    rows = []
    for width in WIDTHS:
        features, labels, mse = extract_features(models[width], test_loader, device)
        accuracy = probes[width].score(features, labels)
        rows.append({
            "bottleneck": width,
            "parameters": count_parameters(models[width]),
            "selected_by_validation_mse": width == chosen["bottleneck"],
            "clean_test_mse": mse,
            "linear_probe_test_accuracy": accuracy,
        })
        print(f"Width {width}: test MSE {mse:.6f}, probe accuracy {accuracy:.2%}")

    write_csv(args.out / "representation_test.csv", rows)

    width = chosen["bottleneck"]
    denoiser = load_autoencoder(args.out, "denoiser", width, device)
    denoising = evaluate_denoising(cnn, models[width], denoiser, test_loader, device)
    write_csv(args.out / "denoising_test.csv", denoising)
    for row in denoising:
        print(f"{row['input']}: fixed CNN accuracy {row['test_accuracy']:.2%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "test"))
    parser.add_argument("--roll")
    parser.add_argument("--data", default="data")
    parser.add_argument("--q2", type=Path, default=Path("runs/q2"))
    parser.add_argument("--out", type=Path, default=Path("runs/q3"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()

    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive.")
    if args.mode == "train" and not args.roll:
        parser.error("Training requires --roll.")
    if args.require_gpu and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this session.")
    if not (args.q2 / "split.npz").is_file():
        parser.error(f"Q2 split.npz is missing under {args.q2}. Check --q2.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}", flush=True)
    if args.mode == "train":
        train(args, device)
    else:
        test(args, device)


if __name__ == "__main__":
    main()