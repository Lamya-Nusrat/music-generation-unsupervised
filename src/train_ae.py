import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import (
    PROCESSED_PIANOROLL_DIR,
    TASK1_DIR,
    BATCH_SIZE,
    AE_EPOCHS,
    LEARNING_RATE,
    DEVICE,
    SEED,
    ensure_directories,
)
from model_ae import LSTMAutoencoder
from seed_utils import set_seed


def load_data():
    # Load the single-style piano-roll split used for Task 1.
    train = np.load(PROCESSED_PIANOROLL_DIR / "task1_train_pianoroll.npy")
    test = np.load(PROCESSED_PIANOROLL_DIR / "task1_test_pianoroll.npy")
    return train, test


def evaluate(model, loader):
    model.eval()
    total = 0.0
    count = 0

    # Disable gradient calculation during evaluation.
    with torch.no_grad():
        for (x,) in loader:
            x = x.to(DEVICE)
            recon, _ = model(x)

            # Reconstruction quality is measured with binary cross entropy.
            loss = F.binary_cross_entropy(recon, x, reduction="sum") / x.size(0)

            total += loss.item() * x.size(0)
            count += x.size(0)

    return total / max(count, 1)


def main():
    ensure_directories()
    set_seed(SEED)

    train_data, test_data = load_data()

    # Wrap NumPy piano-roll arrays as PyTorch datasets.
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

    model = LSTMAutoencoder().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    rows = []

    for epoch in range(1, AE_EPOCHS + 1):
        model.train()
        running = 0.0
        count = 0

        for (x,) in tqdm(train_loader, desc=f"Task 1 AE epoch {epoch}/{AE_EPOCHS}"):
            x = x.to(DEVICE)

            recon, _ = model(x)
            loss = F.binary_cross_entropy(recon, x, reduction="sum") / x.size(0)

            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping helps keep LSTM training stable.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            running += loss.item() * x.size(0)
            count += x.size(0)

        train_loss = running / max(count, 1)
        test_loss = evaluate(model, test_loader)

        rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "test_loss": test_loss,
        })

        print(f"AE epoch {epoch}: train_loss={train_loss:.4f}, test_loss={test_loss:.4f}")

    # Save the trained Autoencoder checkpoint.
    model_path = TASK1_DIR / "models" / "ae.pt"
    torch.save({"model_state_dict": model.state_dict()}, model_path)
    print(f"Saved {model_path}")

    # Save training history for reporting and plotting.
    history = pd.DataFrame(rows)
    history_path = TASK1_DIR / "ae_training_history.csv"
    history.to_csv(history_path, index=False)

    # Plot train and test reconstruction loss over epochs.
    plt.figure()
    plt.plot(history["epoch"], history["train_loss"], label="Train loss")
    plt.plot(history["epoch"], history["test_loss"], label="Test loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross entropy")
    plt.title("Task 1 LSTM Autoencoder Loss")
    plt.legend()

    plot_path = TASK1_DIR / "plots" / "ae_training_loss.png"
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close()

    print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()