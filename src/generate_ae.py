import argparse
import numpy as np
import torch

from config import (
    PROCESSED_PIANOROLL_DIR,
    TASK1_DIR,
    DEVICE,
    AE_NOISE_STD,
    GENERATION_THRESHOLD,
    SEED,
    ensure_directories,
)
from model_ae import LSTMAutoencoder
from midi_utils import piano_roll_to_midi
from seed_utils import set_seed


def make_dense_drum_roll(
    generated: np.ndarray,
    min_note_events: int = 80,
) -> np.ndarray:
    """
    Convert model output probabilities into a binary drum piano-roll.

    Separated top-k predicted cells are used instead of simple thresholding
    to avoid sparse or silent MIDI files.
    """
    binary = np.zeros_like(generated, dtype=np.float32)

    # Sort all time-pitch cells from highest to lowest model probability.
    flat_indices = np.argsort(generated.reshape(-1))[::-1]

    selected = 0
    time_steps, num_pitches = generated.shape

    for flat_idx in flat_indices:
        t = flat_idx // num_pitches
        p = flat_idx % num_pitches

        # Avoid adjacent cells for the same pitch because they merge into one MIDI note.
        t0 = max(0, t - 1)
        t1 = min(time_steps, t + 2)

        if binary[t0:t1, p].sum() == 0:
            binary[t, p] = 1.0
            selected += 1

        if selected >= min_note_events:
            break

    return binary.astype(np.float32)


def main(
    num_samples: int = 5,
    noise_std: float = AE_NOISE_STD,
    threshold: float = GENERATION_THRESHOLD,
    min_note_events: int = 80,
):
    """
    Generate Task 1 Autoencoder MIDI samples.

    The threshold argument is kept for compatibility, but generation uses
    separated top-k drum hits to avoid sparse MIDI exports.
    """
    ensure_directories()
    set_seed(SEED)

    # Load the trained Autoencoder checkpoint.
    model = LSTMAutoencoder().to(DEVICE)
    ckpt = torch.load(TASK1_DIR / "models" / "ae.pt", map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Use test piano-roll samples as starting points for generation.
    data_path = PROCESSED_PIANOROLL_DIR / "task1_test_pianoroll.npy"
    data = np.load(data_path)

    if len(data) == 0:
        raise RuntimeError("No test data available for AE generation.")

    out_dir = TASK1_DIR / "generated_midis"
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for i in range(num_samples):
            x = torch.tensor(
                data[i % len(data)][None, :, :],
                dtype=torch.float32,
            ).to(DEVICE)

            # Encode the input, add latent noise, then decode a new piano-roll.
            z = model.encode(x)
            z = z + noise_std * torch.randn_like(z)

            generated = model.decode(z).squeeze(0).cpu().numpy()

            binary = make_dense_drum_roll(
                generated=generated,
                min_note_events=min_note_events,
            )

            output_path = out_dir / f"task1_ae_sample_{i + 1}.mid"
            piano_roll_to_midi(binary, output_path)
            print(f"Saved {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--noise_std", type=float, default=AE_NOISE_STD)
    parser.add_argument("--threshold", type=float, default=GENERATION_THRESHOLD)
    parser.add_argument("--min_note_events", type=int, default=80)

    args = parser.parse_args()

    main(
        num_samples=args.num_samples,
        noise_std=args.noise_std,
        threshold=args.threshold,
        min_note_events=args.min_note_events,
    )