import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import (
    PROCESSED_PIANOROLL_DIR,
    TASK2_DIR,
    BATCH_SIZE,
    VAE_EPOCHS,
    LEARNING_RATE,
    BETA,
    DEVICE,
    SEED,
    ensure_directories,
)
from model_vae import MusicVAE
from seed_utils import set_seed


def vae_loss(recon, x, mu, logvar):
    # Reconstruction loss measures how closely the decoded piano-roll matches the input.
    recon_loss = F.binary_cross_entropy(recon, x, reduction="sum")

    # KL loss regularizes the latent distribution toward a standard normal distribution.
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    batch_size = x.size(0)

    # BETA controls the strength of the KL regularization term.
    total = (recon_loss + BETA * kl_loss) / batch_size

    return total, recon_loss / batch_size, kl_loss / batch_size


def load_data():
    # Load the full piano-roll dataset used for Task 2 VAE training.
    train = np.load(PROCESSED_PIANOROLL_DIR / "train_pianoroll.npy")
    test = np.load(PROCESSED_PIANOROLL_DIR / "test_pianoroll.npy")

    return train, test


def evaluate(model, loader):
    model.eval()

    total_loss = 0.0
    total_recon = 0.0
    total_kl = 0.0
    count = 0

    # Disable gradients during validation.
    with torch.no_grad():
        for (x,) in loader:
            x = x.to(DEVICE)

            recon, mu, logvar, _ = model(x)
            loss, recon_loss, kl_loss = vae_loss(recon, x, mu, logvar)

            total_loss += loss.item() * x.size(0)
            total_recon += recon_loss.item() * x.size(0)
            total_kl += kl_loss.item() * x.size(0)
            count += x.size(0)

    return (
        total_loss / max(count, 1),
        total_recon / max(count, 1),
        total_kl / max(count, 1),
    )


def main():
    ensure_directories()
    set_seed(SEED)

    train_data, test_data = load_data()

    # Wrap piano-roll arrays as PyTorch datasets.
    train_loader = DataLoader(
        TensorDataset(torch.tensor(train_data, dtype=torch.float32)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(test_data, dtype=torch.float32)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = MusicVAE().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    rows = []

    for epoch in range(1, VAE_EPOCHS + 1):
        model.train()

        running_total = 0.0
        running_recon = 0.0
        running_kl = 0.0
        count = 0

        for (x,) in tqdm(train_loader, desc=f"Task 2 VAE epoch {epoch}/{VAE_EPOCHS}"):
            x = x.to(DEVICE)

            recon, mu, logvar, _ = model(x)
            loss, recon_loss, kl_loss = vae_loss(recon, x, mu, logvar)

            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping helps keep LSTM-based VAE training stable.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            running_total += loss.item() * x.size(0)
            running_recon += recon_loss.item() * x.size(0)
            running_kl += kl_loss.item() * x.size(0)
            count += x.size(0)

        train_total = running_total / max(count, 1)
        train_recon = running_recon / max(count, 1)
        train_kl = running_kl / max(count, 1)

        test_total, test_recon, test_kl = evaluate(model, test_loader)

        rows.append({
            "epoch": epoch,
            "train_total_loss": train_total,
            "train_reconstruction_loss": train_recon,
            "train_kl_loss": train_kl,
            "test_total_loss": test_total,
            "test_reconstruction_loss": test_recon,
            "test_kl_loss": test_kl,
        })

        print(f"VAE epoch {epoch}: train_total={train_total:.4f}, test_total={test_total:.4f}")

    # Save the trained VAE checkpoint.
    model_path = TASK2_DIR / "models" / "vae.pt"
    torch.save({"model_state_dict": model.state_dict()}, model_path)
    print(f"Saved {model_path}")

    # Save training history for reporting and plotting.
    history = pd.DataFrame(rows)
    history_path = TASK2_DIR / "vae_training_history.csv"
    history.to_csv(history_path, index=False)

    # Plot total, reconstruction, and KL losses over training.
    plt.figure()
    plt.plot(history["epoch"], history["train_total_loss"], label="Train total")
    plt.plot(history["epoch"], history["test_total_loss"], label="Test total")
    plt.plot(history["epoch"], history["train_reconstruction_loss"], label="Train reconstruction")
    plt.plot(history["epoch"], history["train_kl_loss"], label="Train KL")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Task 2 VAE Loss")
    plt.legend()

    plot_path = TASK2_DIR / "plots" / "vae_training_loss.png"
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close()

    print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()