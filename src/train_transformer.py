import math
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import (
    PROCESSED_TOKENS_DIR,
    TASK3_DIR,
    BATCH_SIZE,
    TRANSFORMER_EPOCHS,
    TRANSFORMER_LR,
    DEVICE,
    SEED,
    TOKEN_SEQ_LEN,
    ensure_directories,
)
from model_transformer import MusicTransformer
from midi_utils import load_vocab
from seed_utils import set_seed


def evaluate(model, loader):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    # Disable gradients during validation.
    with torch.no_grad():
        for batch in loader:
            seq = batch[0].to(DEVICE)

            # Input tokens predict the next token at each position.
            x = seq[:, :-1]
            y = seq[:, 1:]

            logits = model(x)

            # Sum loss over all tokens so average cross entropy can be computed later.
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                reduction="sum",
            )

            total_loss += loss.item()
            total_tokens += y.numel()

    avg_loss = total_loss / max(total_tokens, 1)

    # Limit exponent input to avoid overflow for very large losses.
    perplexity = math.exp(min(avg_loss, 20.0))

    return avg_loss, perplexity


def main():
    ensure_directories()
    set_seed(SEED)

    # Load tokenized train/test sequences and the saved vocabulary.
    train_data = np.load(PROCESSED_TOKENS_DIR / "train_tokens.npy")
    test_data = np.load(PROCESSED_TOKENS_DIR / "test_tokens.npy")
    token_to_id, _ = load_vocab(PROCESSED_TOKENS_DIR / "vocab.json")
    vocab_size = len(token_to_id)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(train_data, dtype=torch.long)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(test_data, dtype=torch.long)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = MusicTransformer(vocab_size=vocab_size, max_len=TOKEN_SEQ_LEN).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRANSFORMER_LR)

    rows = []

    for epoch in range(1, TRANSFORMER_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_tokens = 0

        for batch in tqdm(train_loader, desc=f"Task 3 Transformer epoch {epoch}/{TRANSFORMER_EPOCHS}"):
            seq = batch[0].to(DEVICE)

            # Shift each sequence into input and next-token target pairs.
            x = seq[:, :-1]
            y = seq[:, 1:]

            logits = model(x)

            # Average cross entropy over all target tokens in the batch.
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                y.reshape(-1),
                reduction="sum",
            ) / y.numel()

            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping helps stabilize Transformer training.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()

        train_ce = total_loss / max(total_tokens, 1)
        train_ppl = math.exp(min(train_ce, 20.0))

        test_ce, test_ppl = evaluate(model, test_loader)

        rows.append({
            "epoch": epoch,
            "train_cross_entropy": train_ce,
            "train_perplexity": train_ppl,
            "test_cross_entropy": test_ce,
            "test_perplexity": test_ppl,
        })

        print(
            f"Transformer epoch {epoch}: "
            f"train_ce={train_ce:.4f}, test_ce={test_ce:.4f}, test_ppl={test_ppl:.2f}"
        )

    # Save the trained Transformer checkpoint.
    model_path = TASK3_DIR / "transformer.pt"
    torch.save({"model_state_dict": model.state_dict(), "vocab_size": vocab_size}, model_path)
    print(f"Saved {model_path}")

    # Save full training history and the final-epoch summary.
    history = pd.DataFrame(rows)

    history_path = TASK3_DIR / "transformer_training_history.csv"
    history.to_csv(history_path, index=False)

    summary_path = TASK3_DIR / "transformer_training_summary.csv"
    history.tail(1).to_csv(summary_path, index=False)

    # Plot train/test cross entropy across epochs.
    plt.figure()
    plt.plot(history["epoch"], history["train_cross_entropy"], label="Train CE")
    plt.plot(history["epoch"], history["test_cross_entropy"], label="Test CE")
    plt.xlabel("Epoch")
    plt.ylabel("Cross entropy")
    plt.title("Task 3 Transformer Loss")
    plt.legend()

    plot_path = TASK3_DIR / "plots" / "transformer_cross_entropy.png"
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close()

    # Plot train/test perplexity across epochs.
    plt.figure()
    plt.plot(history["epoch"], history["train_perplexity"], label="Train perplexity")
    plt.plot(history["epoch"], history["test_perplexity"], label="Test perplexity")
    plt.xlabel("Epoch")
    plt.ylabel("Perplexity")
    plt.title("Task 3 Transformer Perplexity")
    plt.legend()

    plot_path = TASK3_DIR / "plots" / "transformer_perplexity.png"
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()