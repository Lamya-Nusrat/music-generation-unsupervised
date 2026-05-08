import argparse
from pathlib import Path
import torch

from config import (
    PROCESSED_TOKENS_DIR,
    TASK3_DIR,
    DEVICE,
    TOKEN_SEQ_LEN,
    TRANSFORMER_TEMPERATURE,
    TRANSFORMER_TOP_K,
    SEED,
    ensure_directories,
)
from model_transformer import MusicTransformer
from midi_utils import load_vocab, token_ids_to_tokens, tokens_to_midi
from seed_utils import set_seed


def sample_next_token(logits, token_to_id, temperature=1.0, top_k=20):
    # Temperature controls randomness during sampling.
    logits = logits.clone() / max(temperature, 1e-6)

    # Prevent the model from generating control tokens that should not appear in MIDI output.
    for special in ["<PAD>", "<START>", "<UNK>"]:
        idx = token_to_id.get(special)
        if idx is not None:
            logits[idx] = -float("inf")

    # Keep only the top-k most likely tokens before sampling.
    if top_k is not None and top_k > 0 and top_k < logits.numel():
        values, indices = torch.topk(logits, top_k)
        filtered = torch.full_like(logits, -float("inf"))
        filtered[indices] = values
        logits = filtered

    probs = torch.softmax(logits, dim=-1)
    dist = torch.distributions.Categorical(probs)
    return dist.sample().item()


def generate_token_ids(model, token_to_id, max_len=TOKEN_SEQ_LEN, temperature=1.0, top_k=20):
    model.eval()

    start_id = token_to_id["<START>"]
    end_id = token_to_id["<END>"]

    # Generation starts with the START token.
    generated = [start_id]

    with torch.no_grad():
        for _ in range(max_len - 1):
            # Use the most recent tokens as the Transformer context.
            x = torch.tensor([generated[-TOKEN_SEQ_LEN:]], dtype=torch.long).to(DEVICE)

            # Predict the next token from the final position.
            logits = model(x)[0, -1]
            next_id = sample_next_token(logits, token_to_id, temperature=temperature, top_k=top_k)

            generated.append(next_id)

            # Stop early after a valid END token appears.
            if next_id == end_id and len(generated) > 16:
                break

    return generated


def main(
    checkpoint="outputs/task3_transformer/transformer.pt",
    output_dir="outputs/task3_transformer/generated_midis",
    prefix="task3_transformer_sample",
    num_samples=10,
    temperature=TRANSFORMER_TEMPERATURE,
    top_k=TRANSFORMER_TOP_K,
    max_len=TOKEN_SEQ_LEN,
):
    ensure_directories()
    set_seed(SEED)

    # Load the token vocabulary used during Transformer training.
    token_to_id, id_to_token = load_vocab(PROCESSED_TOKENS_DIR / "vocab.json")
    vocab_size = len(token_to_id)

    # Load the trained Transformer model.
    model = MusicTransformer(vocab_size=vocab_size, max_len=TOKEN_SEQ_LEN).to(DEVICE)
    ckpt = torch.load(Path(checkpoint), map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(num_samples):
        # Generate token IDs, convert them back to event tokens, then export as MIDI.
        token_ids = generate_token_ids(model, token_to_id, max_len=max_len, temperature=temperature, top_k=top_k)
        tokens = token_ids_to_tokens(token_ids, id_to_token)

        output_path = out_dir / f"{prefix}_{i + 1}.mid"
        tokens_to_midi(tokens, output_path)

        print(f"Saved {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="outputs/task3_transformer/transformer.pt")
    parser.add_argument("--output_dir", type=str, default="outputs/task3_transformer/generated_midis")
    parser.add_argument("--prefix", type=str, default="task3_transformer_sample")
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=TRANSFORMER_TEMPERATURE)
    parser.add_argument("--top_k", type=int, default=TRANSFORMER_TOP_K)
    parser.add_argument("--max_len", type=int, default=TOKEN_SEQ_LEN)

    args = parser.parse_args()
    main(**vars(args))