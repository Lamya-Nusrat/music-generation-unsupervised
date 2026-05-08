import argparse
import numpy as np

from config import (
    PROCESSED_PIANOROLL_DIR,
    BASELINE_DIR,
    PIANOROLL_SEQ_LEN,
    N_PITCHES,
    SEED,
    ensure_directories,
)
from midi_utils import piano_roll_to_midi
from seed_utils import set_seed


def generate_random_baseline(train_data, num_samples=5):
    out_dir = BASELINE_DIR / "random"

    # Estimate how often each MIDI pitch appears in the training data.
    pitch_prob = train_data.reshape(-1, N_PITCHES).mean(axis=0)
    pitch_prob = np.clip(pitch_prob, 0.0, 0.5)

    for i in range(num_samples):
        # Generate each time step independently using the learned pitch probabilities.
        roll = (np.random.rand(PIANOROLL_SEQ_LEN, N_PITCHES) < pitch_prob).astype(np.float32)

        output_path = out_dir / f"random_baseline_{i + 1}.mid"
        piano_roll_to_midi(roll, output_path, velocity=80)
        print(f"Saved {output_path}")


def generate_markov_baseline(train_data, num_samples=5):
    out_dir = BASELINE_DIR / "markov"

    # Store transition probabilities for each pitch separately.
    p_on_after_on = np.zeros(N_PITCHES, dtype=np.float32)
    p_on_after_off = np.zeros(N_PITCHES, dtype=np.float32)

    # Compare each time step with the following time step.
    flat_current = train_data[:, :-1, :].reshape(-1, N_PITCHES)
    flat_next = train_data[:, 1:, :].reshape(-1, N_PITCHES)

    for pitch in range(N_PITCHES):
        current = flat_current[:, pitch]
        next_state = flat_next[:, pitch]

        on_mask = current == 1
        off_mask = current == 0

        # Estimate the probability that a pitch is active at the next step.
        p_on_after_on[pitch] = next_state[on_mask].mean() if on_mask.any() else 0.0
        p_on_after_off[pitch] = next_state[off_mask].mean() if off_mask.any() else 0.0

    # Initial pitch probabilities are taken from the first frame of each sequence.
    initial_prob = train_data[:, 0, :].mean(axis=0)

    for i in range(num_samples):
        roll = np.zeros((PIANOROLL_SEQ_LEN, N_PITCHES), dtype=np.float32)

        # Sample the first frame, then generate later frames using Markov transitions.
        roll[0] = (np.random.rand(N_PITCHES) < initial_prob).astype(np.float32)

        for t in range(1, PIANOROLL_SEQ_LEN):
            probs = np.where(roll[t - 1] == 1, p_on_after_on, p_on_after_off)
            roll[t] = (np.random.rand(N_PITCHES) < probs).astype(np.float32)

        output_path = out_dir / f"markov_baseline_{i + 1}.mid"
        piano_roll_to_midi(roll, output_path, velocity=80)
        print(f"Saved {output_path}")


def main(num_samples=5):
    ensure_directories()
    set_seed(SEED)

    # Load preprocessed piano-roll training data for baseline generation.
    train_data = np.load(PROCESSED_PIANOROLL_DIR / "train_pianoroll.npy")

    generate_random_baseline(train_data, num_samples=num_samples)
    generate_markov_baseline(train_data, num_samples=num_samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=5)
    args = parser.parse_args()

    main(num_samples=args.num_samples)