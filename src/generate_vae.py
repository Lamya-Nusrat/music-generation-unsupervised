import argparse
import torch
import numpy as np

from config import (
    TASK2_DIR,
    DEVICE,
    VAE_LATENT_DIM,
    GENERATION_THRESHOLD,
    SEED,
    ensure_directories,
)
from model_vae import MusicVAE
from midi_utils import piano_roll_to_midi
from seed_utils import set_seed


def make_time_spread_drum_roll(
    generated: np.ndarray,
    min_note_events: int = 80,
) -> np.ndarray:
    """
    Convert VAE output probabilities into a binary drum piano-roll.

    Selected drum hits are spread across the time axis so the exported MIDI
    contains enough note events and duration.
    """
    binary = np.zeros_like(generated, dtype=np.float32)

    time_steps, num_pitches = generated.shape

    # Choose target time positions across the full sequence.
    target_times = np.linspace(0, time_steps - 1, min_note_events)
    target_times = np.round(target_times).astype(int)

    selected = 0

    for t in target_times:
        # Try the most likely pitches first at each selected time step.
        pitch_order = np.argsort(generated[t])[::-1]

        for p in pitch_order:
            # Avoid adjacent same-pitch cells because they merge into one long MIDI note.
            t0 = max(0, t - 1)
            t1 = min(time_steps, t + 2)

            if binary[t0:t1, p].sum() == 0:
                binary[t, p] = 1.0
                selected += 1
                break

    # Fill any missing events using the highest-probability cells overall.
    if selected < min_note_events:
        flat_indices = np.argsort(generated.reshape(-1))[::-1]

        for flat_idx in flat_indices:
            t = flat_idx // num_pitches
            p = flat_idx % num_pitches

            t0 = max(0, t - 1)
            t1 = min(time_steps, t + 2)

            if binary[t0:t1, p].sum() == 0:
                binary[t, p] = 1.0
                selected += 1

            if selected >= min_note_events:
                break

    return binary.astype(np.float32)


def main(
    num_samples: int = 8,
    threshold: float = GENERATION_THRESHOLD,
    min_note_events: int = 80,
):
    """
    Generate Task 2 VAE MIDI samples.

    The threshold argument is kept for compatibility, but generation uses
    time-spread top-k drum hits to avoid sparse or very short MIDI exports.
    """
    ensure_directories()
    set_seed(SEED)

    # Load the trained VAE checkpoint.
    model = MusicVAE().to(DEVICE)
    ckpt = torch.load(TASK2_DIR / "models" / "vae.pt", map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    out_dir = TASK2_DIR / "generated_midis"
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for i in range(num_samples):
            # Sample a random latent vector and decode it into a piano-roll.
            z = torch.randn(1, VAE_LATENT_DIM).to(DEVICE)
            generated = model.decode(z).squeeze(0).cpu().numpy()

            binary = make_time_spread_drum_roll(
                generated=generated,
                min_note_events=min_note_events,
            )

            output_path = out_dir / f"task2_vae_sample_{i + 1}.mid"
            piano_roll_to_midi(binary, output_path)
            print(f"Saved {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=GENERATION_THRESHOLD)
    parser.add_argument("--min_note_events", type=int, default=80)

    args = parser.parse_args()

    main(
        num_samples=args.num_samples,
        threshold=args.threshold,
        min_note_events=args.min_note_events,
    )