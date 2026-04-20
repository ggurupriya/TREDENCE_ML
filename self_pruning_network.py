import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import numpy as np
import matplotlib
matplotlib.use("Agg")          
import matplotlib.pyplot as plt
import os, json, time

try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
    OUTPUT_DIR = "/content/drive/MyDrive/pruning_outputs"
    print("✓ Google Drive mounted — outputs will be saved permanently.")
except Exception:

    OUTPUT_DIR = "outputs"
    print("Not in Colab — outputs will be saved to ./outputs/")

class PrunableLinear(nn.Module):

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard weight & bias – identical initialisation to nn.Linear
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=0.01)  # He init

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        self.gate_scores = nn.Parameter(torch.full((out_features, in_features), 0.2))

    def gates(self) -> torch.Tensor:
        """Returns the actual gate values in (0, 1) via sigmoid."""
        return torch.sigmoid(self.gate_scores)

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of current gate values.
        Minimising this term pulls every gate toward 0.
        """
        return self.gates().sum()          
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates        = self.gates()                   
        pruned_w     = self.weight * gates             
        return F.linear(x, pruned_w, self.bias)        

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}")

class SelfPruningNet(nn.Module):
   
    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),

            PrunableLinear(3072, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),

            PrunableLinear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),

            PrunableLinear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            PrunableLinear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def total_sparsity_loss(self) -> torch.Tensor:
        """Sum of L1 gate losses across all PrunableLinear layers."""
        loss = torch.tensor(0.0, device=next(self.parameters()).device)
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                loss = loss + module.sparsity_loss()
        return loss

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """
        Fraction of weights whose gate value is below `threshold`.
        A gate below the threshold is considered 'pruned'.
        """
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                all_gates.append(module.gates().detach().cpu().flatten())
        all_gates = torch.cat(all_gates)
        pruned    = (all_gates < threshold).float().sum()
        return (pruned / all_gates.numel()).item()

    def all_gate_values(self) -> np.ndarray:
        """Collect every gate value for plotting."""
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                all_gates.append(module.gates().detach().cpu().flatten().numpy())
        return np.concatenate(all_gates)

def get_cifar10_loaders(batch_size: int = 128):
    """Download and return train / test DataLoaders for CIFAR-10."""
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.CIFAR10("./data", train=True,  download=True, transform=train_tf)
    test_ds  = datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=256,        shuffle=False,
                              num_workers=2, pin_memory=True)
    return train_loader, test_loader

def train_one_epoch(model, loader, optimizer, lambda_sparse, device):
    """
    Single training epoch.

    Total Loss = CrossEntropy(logits, labels)
               + λ * Σ sigmoid(gate_scores)       [L1 sparsity term]
    """
    model.train()
    total_loss = total_cls = total_sparse = correct = n = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        logits      = model(images)
        cls_loss    = F.cross_entropy(logits, labels)
        sparse_loss = model.total_sparsity_loss()
        loss        = cls_loss + lambda_sparse * sparse_loss

        loss.backward()
        optimizer.step()

        bs              = labels.size(0)
        total_loss     += loss.item()    * bs
        total_cls      += cls_loss.item()* bs
        total_sparse   += sparse_loss.item()
        correct        += (logits.argmax(1) == labels).sum().item()
        n              += bs

    return {
        "loss":   total_loss   / n,
        "cls":    total_cls    / n,
        "sparse": total_sparse,         
        "acc":    correct / n,
    }


@torch.no_grad()
def evaluate(model, loader, device):
    """Return test accuracy and average cross-entropy loss."""
    model.eval()
    correct = total_loss = n = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits         = model(images)
        total_loss    += F.cross_entropy(logits, labels, reduction="sum").item()
        correct       += (logits.argmax(1) == labels).sum().item()
        n             += labels.size(0)
    return {"acc": correct / n, "loss": total_loss / n}


def run_experiment(lambda_sparse: float,
                   train_loader, test_loader,
                   epochs: int = 30,
                   lr: float   = 1e-3,
                   device: str = "cpu") -> dict:
    """
    Train a SelfPruningNet for the given λ and return summary statistics.
    """
    print(f"\n{'='*60}")
    print(f"  λ = {lambda_sparse}   |   epochs = {epochs}")
    print(f"{'='*60}")

    model     = SelfPruningNet().to(device)
    # Adam optimises both weight and gate_scores simultaneously.
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    t0      = time.time()

    for epoch in range(1, epochs + 1):
        tr  = train_one_epoch(model, train_loader, optimizer, lambda_sparse, device)
        val = evaluate(model, test_loader, device)
        scheduler.step()

        sparsity = model.sparsity_level()
        history.append({**tr, "val_acc": val["acc"], "sparsity": sparsity})

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"cls={tr['cls']:.4f}  sparse={tr['sparse']:.1f}  "
                  f"train_acc={tr['acc']:.3f}  val_acc={val['acc']:.3f}  "
                  f"sparsity={sparsity:.2%}")

    elapsed    = time.time() - t0
    test_stats = evaluate(model, test_loader, device)
    sparsity   = model.sparsity_level()
    gate_vals  = model.all_gate_values()

    print(f"\n  ✓ Done  ({elapsed:.0f}s)  |  "
          f"Test Acc = {test_stats['acc']:.4f}  |  Sparsity = {sparsity:.2%}")

    return {
        "lambda":    lambda_sparse,
        "test_acc":  test_stats["acc"],
        "sparsity":  sparsity,
        "history":   history,
        "gate_vals": gate_vals,
        "model":     model,
    }


def plot_gate_distribution(results: list, best_idx: int, out_path: str):
    """
    For the best model: histogram of all final gate values.
    A successful pruning shows a large spike near 0 and a secondary
    cluster of non-zero (active) gates.
    """
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 4))
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        gv    = res["gate_vals"]
        lam   = res["lambda"]
        n_tot = len(gv)
        n_pru = (gv < 1e-2).sum()

        ax.hist(gv, bins=80, color="#4c72b0", edgecolor="none", alpha=0.85)
        ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.2,
                   label=f"Prune threshold (0.01)")
        ax.set_title(
            f"λ = {lam}\n"
            f"Sparsity = {res['sparsity']:.1%}   "
            f"Acc = {res['test_acc']:.3f}",
            fontsize=11
        )
        ax.set_xlabel("Gate value  sigmoid(gate_score)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        # Annotate the spike at 0
        ax.text(0.03, 0.88,
                f"{n_pru}/{n_tot} pruned",
                transform=ax.transAxes, fontsize=9,
                color="red")

    fig.suptitle("Distribution of Final Gate Values", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Plot saved → {out_path}")


def plot_training_curves(results: list, out_path: str):
    """Val accuracy and sparsity over training epochs for each λ."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]
    for res, col in zip(results, colors):
        lam  = res["lambda"]
        hist = res["history"]
        eps  = list(range(1, len(hist) + 1))
        ax1.plot(eps, [h["val_acc"]  for h in hist], color=col, label=f"λ={lam}")
        ax2.plot(eps, [h["sparsity"] for h in hist], color=col, label=f"λ={lam}")

    ax1.set_title("Validation Accuracy over Epochs")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy"); ax1.legend()

    ax2.set_title("Sparsity Level over Epochs")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Sparsity (fraction pruned)"); ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Training curves saved → {out_path}")


if __name__ == "__main__":

    DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
    EPOCHS       = 30          # increase to 50-60 for better accuracy
    BATCH_SIZE   = 128
    LEARNING_RATE= 1e-3
    LAMBDAS      = [1e-5, 1e-4, 1e-3]   # low, medium, high sparsity pressure

    print(f"Device : {DEVICE}")
    print(f"Epochs : {EPOCHS}  |  Batch : {BATCH_SIZE}  |  λ values : {LAMBDAS}")

    train_loader, test_loader = get_cifar10_loaders(BATCH_SIZE)

    results = []
    for lam in LAMBDAS:
        res = run_experiment(
            lambda_sparse = lam,
            train_loader  = train_loader,
            test_loader   = test_loader,
            epochs        = EPOCHS,
            lr            = LEARNING_RATE,
            device        = DEVICE,
        )
        results.append(res)

    print("\n\n" + "="*55)
    print(f"  {'Lambda':<12} {'Test Accuracy':>15} {'Sparsity (%)':>14}")
    print("="*55)
    for res in results:
        print(f"  {res['lambda']:<12}  {res['test_acc']:>14.4f}  {res['sparsity']*100:>12.2f}%")
    print("="*55)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plot_gate_distribution(results, best_idx=0,
                           out_path=f"{OUTPUT_DIR}/gate_distribution.png")
    plot_training_curves(results,
                         out_path=f"{OUTPUT_DIR}/training_curves.png")

    summary = [{
        "lambda":   r["lambda"],
        "test_acc": round(r["test_acc"], 4),
        "sparsity": round(r["sparsity"] * 100, 2),
    } for r in results]
    with open(f"{OUTPUT_DIR}/results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Summary saved → {OUTPUT_DIR}/results_summary.json")
    print("\nDone! ✓")
