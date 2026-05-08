import argparse
import numpy as np
import torch

from config import (
    PROCESSED_PIANOROLL_DIR,
    TASK2_DIR,
    DEVICE,
    GENERATION_THRESHOLD,
    SEED,
    ensure_directories,
)
from model_vae import MusicVAE
from midi_utils import piano_roll_to_midi
from seed_utils import set_seed


def make_dense_drum_roll(
    generated: np.ndarray,
    min_note_events: int = 80,
) -> np.ndarray:
    """
    Convert VAE interpolation output probabilities into a binary drum piano-roll.

    Strong predicted cells are selected while avoiding adjacent same-pitch cells,
    which can merge into long MIDI notes during export.
    """
    binary = np.zeros_like(generated, dtype=np.float32)

    # Sort all time-pitch cells from highest to lowest predicted probability.
    flat_indices = np.argsort(generated.reshape(-1))[::-1]

    selected = 0
    time_steps, num_pitches = generated.shape

    for flat_idx in flat_indices:
        t = flat_idx // num_pitches
        p = flat_idx % num_pitches

        # Keep same-pitch hits separated so they remain distinct MIDI events.
        t0 = max(0, t - 1)
        t1 = min(time_steps, t + 2)

        if binary[t0:t1, p].sum() == 0:
            binary[t, p] = 1.0
            selected += 1

        if selected >= min_note_events:
            break

    return binary.astype(np.float32)


def main(
    num_steps: int = 5,
    threshold: float = GENERATION_THRESHOLD,
    min_note_events: int = 80,
):
    """
    Generate VAE latent interpolation samples.

    The threshold argument is kept for compatibility, but final conversion uses
    separated top-k drum hits to produce valid MIDI outputs.
    """
    ensure_directories()
    set_seed(SEED)

    # Load the trained VAE checkpoint.
    model = MusicVAE().to(DEVICE)
    ckpt = torch.load(TASK2_DIR / "models" / "vae.pt", map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Use two test sequences as interpolation endpoints.
    data = np.load(PROCESSED_PIANOROLL_DIR / "test_pianoroll.npy")

    if len(data) < 2:
        raise RuntimeError("Need at least two test sequences for latent interpolation.")

    x1 = torch.tensor(data[0][None, :, :], dtype=torch.float32).to(DEVICE)
    x2 = torch.tensor(data[1][None, :, :], dtype=torch.float32).to(DEVICE)

    out_dir = TASK2_DIR / "interpolations"
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        mu1, _ = model.encode(x1)
        mu2, _ = model.encode(x2)

        for i, alpha in enumerate(np.linspace(0.0, 1.0, num_steps), start=1):
            # Linearly interpolate between the two latent vectors.
            z = (1.0 - alpha) * mu1 + alpha * mu2
            generated = model.decode(z).squeeze(0).cpu().numpy()

            binary = make_dense_drum_roll(
                generated=generated,
                min_note_events=min_note_events,
            )

            output_path = out_dir / f"vae_interpolation_{i}.mid"
            piano_roll_to_midi(binary, output_path)
            print(f"Saved {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_steps", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=GENERATION_THRESHOLD)
    parser.add_argument("--min_note_events", type=int, default=80)

    args = parser.parse_args()

    main(
        num_steps=args.num_steps,
        threshold=args.threshold,
        min_note_events=args.min_note_events,
    )