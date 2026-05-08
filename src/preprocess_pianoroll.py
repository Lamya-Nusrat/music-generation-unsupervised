import argparse
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from config import (
    RAW_MIDI_DIR,
    TASK1_SINGLE_GENRE_DIR,
    PROCESSED_PIANOROLL_DIR,
    PIANOROLL_SEQ_LEN,
    PIANOROLL_STRIDE,
    SEED,
    ensure_directories,
)
from midi_utils import find_midi_files, midi_to_piano_roll, segment_piano_roll
from seed_utils import set_seed


def collect_sequences(midi_files, label):
    all_sequences = []
    failed = 0

    # Convert each MIDI file into one or more fixed-length piano-roll sequences.
    for midi_file in tqdm(midi_files, desc=f"Piano-roll preprocessing: {label}"):
        try:
            roll = midi_to_piano_roll(midi_file)
            sequences = segment_piano_roll(
                roll,
                seq_len=PIANOROLL_SEQ_LEN,
                stride=PIANOROLL_STRIDE,
            )
            all_sequences.extend(sequences)

        except Exception as exc:
            failed += 1
            print(f"Skipping {midi_file}: {exc}")

    if len(all_sequences) == 0:
        raise RuntimeError(f"No valid piano-roll sequences found for {label}.")

    arr = np.asarray(all_sequences, dtype=np.float32)

    print(f"{label}: sequences={arr.shape}, failed_files={failed}")

    return arr


def save_split(array, train_name, test_name):
    if len(array) < 2:
        raise RuntimeError("Need at least 2 sequences for train/test split.")

    # Use a fixed random seed so the train/test split is reproducible.
    train, test = train_test_split(
        array,
        test_size=0.2,
        random_state=SEED,
        shuffle=True,
    )

    np.save(PROCESSED_PIANOROLL_DIR / train_name, train)
    np.save(PROCESSED_PIANOROLL_DIR / test_name, test)

    print(f"Saved {train_name}: {train.shape}")
    print(f"Saved {test_name}: {test.shape}")


def main(max_files=None):
    ensure_directories()
    set_seed(SEED)

    # Collect all MIDI files for the main dataset used by the VAE and Transformer.
    all_files = find_midi_files(RAW_MIDI_DIR)

    # Task 1 files are intentionally kept inside the full dataset pool.
    if max_files is not None:
        all_files = all_files[:max_files]

    if not all_files:
        raise FileNotFoundError(f"No MIDI files found in {RAW_MIDI_DIR}")

    all_sequences = collect_sequences(all_files, "all_dataset")
    save_split(all_sequences, "train_pianoroll.npy", "test_pianoroll.npy")

    # Collect the smaller single-style subset used for Task 1 Autoencoder training.
    task1_files = find_midi_files(TASK1_SINGLE_GENRE_DIR)

    if task1_files:
        if max_files is not None:
            task1_files = task1_files[:max_files]

        task1_sequences = collect_sequences(task1_files, "task1_single_genre")

    else:
        print("WARNING: data/raw_midi/task1_single_genre not found or empty. Falling back to all_dataset for Task 1.")
        task1_sequences = all_sequences

    save_split(task1_sequences, "task1_train_pianoroll.npy", "task1_test_pianoroll.npy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_files", type=int, default=None, help="Optional file limit for quick testing.")

    args = parser.parse_args()

    main(max_files=args.max_files)