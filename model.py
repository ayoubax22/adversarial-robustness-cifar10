#!/usr/bin/env python3
"""CIFAR-10 ConvNet with FGSM/PGD attacks and PGD adversarial training."""

import os
import argparse
import csv
from typing import Optional, Callable, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

import numpy as np
from torchvision.utils import make_grid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


#  Device & defaults

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

# must match the checkpoint shipped in the repo, load_for_testing() depends on it
DEFAULT_MODEL_FILE = "models/default_model.pth"


#  Utility helpers

def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def init_history() -> Dict[str, List[float]]:
    return {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],        # training accuracy (on adversarial examples)
        "test_clean_acc": [],   # test accuracy on clean data
        "test_fgsm_acc": [],    # test accuracy under FGSM
        "test_pgd_acc": [],     # test accuracy under PGD
    }


def save_history_csv(history: Dict[str, List[float]], out_path: str) -> None:
    ensure_dir(os.path.dirname(out_path))
    keys = list(history.keys())
    n = len(history["epoch"])

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for i in range(n):
            writer.writerow([history[k][i] for k in keys])

    print(f"[INFO] Saved training history to: {out_path}")


def save_hparam_results_csv(results: List[Dict[str, float]], out_path: str) -> None:
    ensure_dir(os.path.dirname(out_path))
    fieldnames = ["eps", "clean_acc", "fgsm_acc", "pgd_acc"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print(f"[INFO] Saved hyperparameter sweep table to: {out_path}")


def plot_train_test_accuracy(
    history: Dict[str, List[float]],
    out_path: str,
    eps: float = None,
    alpha: float = None,
    train_pgd_iters: int = None,
) -> None:
    ensure_dir(os.path.dirname(out_path))

    epochs = history["epoch"]
    train_acc = history["train_acc"]
    test_clean_acc = history["test_clean_acc"]

    fig, ax = plt.subplots()
    # Train: solid line, default color C0
    ax.plot(epochs, train_acc, "-", label="Train (PGD adversarial)")
    # Test (clean): dashed line, color C1 by default
    ax.plot(epochs, test_clean_acc, "--", label="Test (clean)")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")

    title = "CIFAR-10 Train vs Test (clean) Accuracy"
    subtitle_parts = []
    if eps is not None:
        subtitle_parts.append(f"eps={eps:.5f} (~{eps*255:.1f}/255)")
    if alpha is not None:
        subtitle_parts.append(f"alpha={alpha:.5f}")
    if train_pgd_iters is not None:
        subtitle_parts.append(f"train_PGD_iters={train_pgd_iters}")
    if subtitle_parts:
        title += "\n" + ", ".join(subtitle_parts)

    ax.set_title(title)
    ax.grid(True, linestyle=":")
    ax.legend()

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved train/test accuracy plot to: {out_path}")


def plot_test_attack_accuracies(
    history: Dict[str, List[float]],
    out_path: str,
    eps: float = None,
    alpha: float = None,
    train_pgd_iters: int = None,
    eval_pgd_iters: int = None,
) -> None:
    ensure_dir(os.path.dirname(out_path))

    epochs = history["epoch"]
    clean = history["test_clean_acc"]
    fgsm = history["test_fgsm_acc"]
    pgd = history["test_pgd_acc"]

    fig, ax = plt.subplots()

    ax.plot(epochs, clean, "-o", label="Test clean")

    if eps is not None:
        fgsm_label = f"Test FGSM (eps={eps:.5f})"
        pgd_label = f"Test PGD (eps={eps:.5f})"
    else:
        fgsm_label = "Test FGSM"
        pgd_label = "Test PGD"

    ax.plot(epochs, fgsm, "--s", label=fgsm_label)
    ax.plot(epochs, pgd, "-.^", label=pgd_label)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")

    title = "CIFAR-10 Test Accuracies under Attacks"
    subtitle_parts = []
    if eps is not None:
        subtitle_parts.append(f"eps={eps:.5f} (~{eps*255:.1f}/255)")
    if alpha is not None:
        subtitle_parts.append(f"alpha={alpha:.5f}")
    if train_pgd_iters is not None:
        subtitle_parts.append(f"train_PGD_iters={train_pgd_iters}")
    if eval_pgd_iters is not None:
        subtitle_parts.append(f"eval_PGD_iters={eval_pgd_iters}")
    if subtitle_parts:
        title += "\n" + ", ".join(subtitle_parts)

    ax.set_title(title)
    ax.grid(True, linestyle=":")
    ax.legend()

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved test-attack accuracy plot to: {out_path}")


def save_clean_vs_adv_examples(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    eps: float = 8 / 255,
    device: torch.device = device,
    out_path: str = "figures/examples_clean_pgd.png",
    num_images: int = 8,
) -> None:
    """Save a grid of clean images (top row) and their PGD counterparts (bottom row)."""
    ensure_dir(os.path.dirname(out_path))

    model.eval()
    images, labels = next(iter(dataloader))
    images, labels = images[:num_images].to(device), labels[:num_images].to(device)

    with torch.no_grad():
        pred_clean = model(images).argmax(dim=1)

    adv_images = pgd_attack(
        model, images, labels,
        eps=eps, alpha=eps / 4, iters=20, random_start=True
    )

    with torch.no_grad():
        pred_adv = model(adv_images).argmax(dim=1)

    all_imgs = torch.cat([images.cpu(), adv_images.cpu()], dim=0)
    grid = make_grid(all_imgs, nrow=num_images)
    grid_np = grid.numpy().transpose(1, 2, 0)

    fig, ax = plt.subplots(figsize=(1.5 * num_images, 3))
    ax.imshow(np.clip(grid_np, 0, 1))
    title = f"Top: clean — Bottom: PGD (eps={eps:.5f} ~ {eps*255:.1f}/255)"
    ax.set_title(title)
    ax.axis("off")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    print(f"[INFO] Saved clean vs adversarial examples to: {out_path}")
    print("[INFO] Clean predictions:     ", pred_clean.tolist())
    print("[INFO] Adversarial predictions:", pred_adv.tolist())


#  Model definition
class PreActBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_c)
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.shortcut = None
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(x))
        sc = x if self.shortcut is None else self.shortcut(out)
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        return out + sc


class Net(nn.Module):
    """PreAct ResNet-18 at half width (~2.8M params, keeps the checkpoint small)."""

    def __init__(self, width: int = 32):
        super().__init__()
        w = width
        self.conv1 = nn.Conv2d(3, w, 3, stride=1, padding=1, bias=False)
        self.layer1 = self._make_layer(w, w, 2, 1)
        self.layer2 = self._make_layer(w, 2 * w, 2, 2)
        self.layer3 = self._make_layer(2 * w, 4 * w, 2, 2)
        self.layer4 = self._make_layer(4 * w, 8 * w, 2, 2)
        self.bn = nn.BatchNorm2d(8 * w)
        self.fc = nn.Linear(8 * w, 10)

    @staticmethod
    def _make_layer(in_c: int, out_c: int, n_blocks: int, stride: int) -> nn.Sequential:
        layers = [PreActBlock(in_c, out_c, stride)]
        layers += [PreActBlock(out_c, out_c, 1) for _ in range(n_blocks - 1)]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = F.relu(self.bn(x))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)

    def load_for_testing(self, project_dir: str = ".") -> None:
        """Load the shipped checkpoint; entry point used by test_project.py."""
        model_path = os.path.join(project_dir, DEFAULT_MODEL_FILE)
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        state_dict = torch.load(model_path, map_location="cpu")
        self.load_state_dict(state_dict)
        self.eval()
        print(f"[INFO] Loaded model from: {model_path}")


#  Attacks

def fgsm_attack(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    """Standard FGSM attack (L-infinity)."""
    model.eval()
    x_adv = x.detach().clone().requires_grad_(True)

    logits = model(x_adv)
    loss = F.cross_entropy(logits, y)
    model.zero_grad()
    loss.backward()

    x_adv = x_adv + eps * x_adv.grad.sign()
    x_adv = torch.clamp(x_adv, 0, 1)
    return x_adv.detach()


def pgd_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float = 8/255,
    alpha: float = 2/255,
    iters: int = 10,
    random_start: bool = True,
) -> torch.Tensor:
    """Projected Gradient Descent (PGD) attack (L-infinity)."""
    model.eval()
    x_orig = x.detach()

    if random_start:
        x_adv = x_orig + torch.empty_like(x_orig).uniform_(-eps, eps)
        x_adv = torch.clamp(x_adv, 0, 1)
    else:
        x_adv = x_orig.clone()

    for _ in range(iters):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        loss = F.cross_entropy(logits, y)
        model.zero_grad()
        loss.backward()

        with torch.no_grad():
            x_adv = x_adv + alpha * x_adv.grad.sign()
            delta = torch.clamp(x_adv - x_orig, -eps, eps)
            x_adv = torch.clamp(x_orig + delta, 0, 1)

    return x_adv.detach()


#  Data

def get_dataloaders(batch_size: int = 128, num_workers: int = 2):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_train
    )
    testset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test
    )

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return trainloader, testloader


#  Evaluation helper

def evaluate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    attack_fn: Optional[Callable] = None,
    attack_params: Optional[Dict] = None,
) -> float:
    """Evaluate accuracy, optionally under an attack."""
    model.eval()
    total = 0
    correct = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        if attack_fn is not None:
            images = attack_fn(model, images, labels, **(attack_params or {}))

        with torch.no_grad():
            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total



#  Training

def train_adversarial(
    model: nn.Module,
    trainloader: torch.utils.data.DataLoader,
    testloader: torch.utils.data.DataLoader,
    epochs: int = 20,
    eps: float = 8/255,
    alpha: float = 2/255,
    iters: int = 7,
    lr: float = 0.1,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    device: torch.device = device,
) -> Dict[str, List[float]]:
    """PGD adversarial training; logs clean/FGSM/PGD test accuracy each epoch."""
    model.to(device)
    history = init_history()

    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[epochs // 2, int(0.75 * epochs)], gamma=0.1
    )

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        correct = 0
        running_loss = 0.0

        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            adv_images = pgd_attack(
                model, images, labels,
                eps=eps, alpha=alpha, iters=iters, random_start=True
            )
            # pgd_attack switches to eval mode; restore train mode so
            # BatchNorm statistics are updated on the adversarial batch
            model.train()

            optimizer.zero_grad()
            logits = model(adv_images)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        scheduler.step()

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total

        # Test accuracies (clean, FGSM, PGD)
        test_clean_acc = evaluate(model, testloader, device)
        test_fgsm_acc = evaluate(
            model, testloader, device,
            attack_fn=fgsm_attack, attack_params={"eps": eps}
        )
        test_pgd_acc = evaluate(
            model, testloader, device,
            attack_fn=pgd_attack,
            attack_params={"eps": eps, "alpha": alpha, "iters": 10, "random_start": True},
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_clean_acc"].append(test_clean_acc)
        history["test_fgsm_acc"].append(test_fgsm_acc)
        history["test_pgd_acc"].append(test_pgd_acc)

        print(
            f"Epoch [{epoch:2d}/{epochs}] "
            f"Loss={train_loss:.4f} "
            f"TrainAcc={train_acc:.2f}% "
            f"TestClean={test_clean_acc:.2f}% "
            f"TestFGSM={test_fgsm_acc:.2f}% "
            f"TestPGD={test_pgd_acc:.2f}%"
        )

    return history


#  Hyperparameter sweep

def run_hparam_sweep(
    trainloader: torch.utils.data.DataLoader,
    testloader: torch.utils.data.DataLoader,
    eps_values: List[float],
    epochs: int = 10,
    device: torch.device = device,
) -> List[Dict[str, float]]:
    """Train one model per epsilon to measure the robustness/accuracy trade-off."""
    results = []

    for eps in eps_values:
        print(f"\n=== Hyperparameter sweep: eps={eps:.5f} (~{eps*255:.1f}/255) ===")
        model = Net().to(device)

        history = train_adversarial(
            model, trainloader, testloader,
            epochs=epochs, eps=eps, alpha=eps/4, iters=7, device=device,
        )

        tag = f"eps_{int(eps * 255)}"
        save_history_csv(history, f"results/history_{tag}.csv")
        plot_train_test_accuracy(
            history,
            f"figures/train_test_accuracy_{tag}.png",
            eps=eps,
            alpha=eps/4,
            train_pgd_iters=7,
        )
        plot_test_attack_accuracies(
            history,
            f"figures/test_attack_accuracies_{tag}.png",
            eps=eps,
            alpha=eps/4,
            train_pgd_iters=7,
            eval_pgd_iters=10,
        )

        # Final accuracies for this epsilon (last epoch)
        clean_acc = history["test_clean_acc"][-1]
        fgsm_acc = history["test_fgsm_acc"][-1]
        pgd_acc = history["test_pgd_acc"][-1]

        results.append({
            "eps": eps,
            "clean_acc": clean_acc,
            "fgsm_acc": fgsm_acc,
            "pgd_acc": pgd_acc,
        })

        print(
            f"[SWEEP] eps={eps:.5f}: "
            f"clean_acc={clean_acc:.2f}%, "
            f"fgsm_acc={fgsm_acc:.2f}%, "
            f"pgd_acc={pgd_acc:.2f}%"
        )

    return results


def plot_hparam_tradeoff(
    results: List[Dict[str, float]],
    out_path: str,
    train_epochs: int = None,
    train_pgd_iters: int = None,
    eval_pgd_iters: int = None,
) -> None:
    ensure_dir(os.path.dirname(out_path))

    eps_vals = [r["eps"] * 255 for r in results]
    clean_accs = [r["clean_acc"] for r in results]
    fgsm_accs = [r["fgsm_acc"] for r in results]
    pgd_accs = [r["pgd_acc"] for r in results]

    fig, ax = plt.subplots()
    ax.plot(eps_vals, clean_accs, "o-", label="Clean accuracy")
    ax.plot(eps_vals, fgsm_accs, "s--", label="FGSM accuracy")
    ax.plot(eps_vals, pgd_accs, "d-.", label="PGD accuracy")

    ax.set_xlabel("epsilon (0–255 scale)")
    ax.set_ylabel("Accuracy (%)")

    title = "Epsilon vs Accuracy Trade-off (CIFAR-10)"
    subtitle_parts = []
    if train_epochs is not None:
        subtitle_parts.append(f"train_epochs={train_epochs}")
    if train_pgd_iters is not None:
        subtitle_parts.append(f"train_PGD_iters={train_pgd_iters}")
    if eval_pgd_iters is not None:
        subtitle_parts.append(f"eval_PGD_iters={eval_pgd_iters}")
    if subtitle_parts:
        title += "\n" + ", ".join(subtitle_parts)

    ax.set_title(title)
    ax.grid(True, linestyle=":")
    ax.legend()

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved epsilon trade-off plot to: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="CIFAR-10 adversarial training (FGSM + PGD) with logging and plots."
    )
    parser.add_argument("--force-train", action="store_true", help="Train from scratch.")
    parser.add_argument("--model-file", type=str, default=DEFAULT_MODEL_FILE,
                        help="Path to the model weights file.")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs.")
    parser.add_argument("--eps", type=float, default=8/255, help="PGD epsilon.")
    parser.add_argument("--alpha", type=float, default=2/255, help="PGD step size.")
    parser.add_argument("--pgd-iters", type=int, default=7, help="PGD iterations (training).")
    parser.add_argument("--hparam-sweep", action="store_true",
                        help="Run a small epsilon hyperparameter sweep.")
    args = parser.parse_args()

    ensure_dir(os.path.dirname(args.model_file))

    trainloader, testloader = get_dataloaders(batch_size=args.batch_size)

    # Hyperparameter sweep mode
    if args.hparam_sweep:
        eps_values = [4/255, 8/255, 12/255]
        sweep_epochs = min(args.epochs, 10)
        results = run_hparam_sweep(
            trainloader,
            testloader,
            eps_values=eps_values,
            epochs=sweep_epochs,
            device=device,
        )
        save_hparam_results_csv(results, "results/hparam_eps_results.csv")
        plot_hparam_tradeoff(
            results,
            "figures/hparam_tradeoff_eps.png",
            train_epochs=sweep_epochs,
            train_pgd_iters=7,
            eval_pgd_iters=10,
        )
        return

    # Normal training/evaluation mode
    model = Net().to(device)

    if args.force_train or not os.path.isfile(args.model_file):
        print("[INFO] Training model with PGD adversarial training...")
        history = train_adversarial(
            model,
            trainloader,
            testloader,
            epochs=args.epochs,
            eps=args.eps,
            alpha=args.alpha,
            iters=args.pgd_iters,
            device=device,
        )

        torch.save(model.state_dict(), args.model_file)
        print(f"[INFO] Saved model to: {args.model_file}")

        save_history_csv(history, "results/training_history.csv")
        plot_train_test_accuracy(
            history,
            "figures/train_test_accuracy.png",
            eps=args.eps,
            alpha=args.alpha,
            train_pgd_iters=args.pgd_iters,
        )
        plot_test_attack_accuracies(
            history,
            "figures/test_attack_accuracies.png",
            eps=args.eps,
            alpha=args.alpha,
            train_pgd_iters=args.pgd_iters,
            eval_pgd_iters=10,
        )
        save_clean_vs_adv_examples(
            model,
            testloader,
            eps=args.eps,
            device=device,
            out_path="figures/examples_clean_pgd.png",
            num_images=8,
        )
    else:
        print(f"[INFO] Loading existing model from: {args.model_file}")
        state_dict = torch.load(args.model_file, map_location="cpu")
        model.load_state_dict(state_dict)
        model.to(device)

    # Final evaluation
    print("[INFO] Final evaluation on test set...")

    clean_acc = evaluate(model, testloader, device=device)
    fgsm_acc = evaluate(
        model,
        testloader,
        device=device,
        attack_fn=fgsm_attack,
        attack_params={"eps": args.eps},
    )
    pgd_acc = evaluate(
        model,
        testloader,
        device=device,
        attack_fn=pgd_attack,
        attack_params={"eps": args.eps, "alpha": args.alpha, "iters": 20, "random_start": True},
    )

    print("\n=== Final results ===")
    print(f"Clean accuracy: {clean_acc:.2f}%")
    print(f"FGSM accuracy:  {fgsm_acc:.2f}%")
    print(f"PGD accuracy:   {pgd_acc:.2f}%")


if __name__ == "__main__":
    main()
