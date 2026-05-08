import argparse
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from config import (
    RAW_MIDI_DIR,
    PROCESSED_TOKENS_DIR,
    TOKEN_SEQ_LEN,
    TOKEN_STRIDE,
    SEED,
    ensure_directories,
)
from midi_utils import find_midi_files, midi_to_event_tokens, build_fixed_vocab, save_vocab
from seed_utils import set_seed


def segment_token_ids(token_ids, seq_len=TOKEN_SEQ_LEN, stride=TOKEN_STRIDE):
    """Return windows of length seq_len + 1 so input and target can be shifted."""
    windows = []
    needed = seq_len + 1

    if len(token_ids) < needed:
        return windows

    # Create overlapping token windows for Transformer training.
    for start in range(0, len(token_ids) - needed + 1, stride):
        windows.append(token_ids[start:start + needed])

    return windows


def main(max_files=None):
    ensure_directories()
    set_seed(SEED)

    # Build and save the fixed vocabulary used for token encoding and decoding.
    token_to_id, id_to_token = build_fixed_vocab()
    save_vocab(token_to_id, id_to_token, PROCESSED_TOKENS_DIR / "vocab.json")

    midi_files = find_midi_files(RAW_MIDI_DIR)

    if max_files is not None:
        midi_files = midi_files[:max_files]

    if not midi_files:
        raise FileNotFoundError(f"No MIDI files found in {RAW_MIDI_DIR}")

    unk_id = token_to_id["<UNK>"]
    segments = []
    failed = 0

    # Convert each MIDI file into event tokens, then into fixed-length token windows.
    for midi_file in tqdm(midi_files, desc="Token preprocessing"):
        try:
            tokens = midi_to_event_tokens(midi_file)

            if not tokens:
                continue

            token_ids = [token_to_id.get(t, unk_id) for t in tokens]
            segments.extend(segment_token_ids(token_ids))

        except Exception as exc:
            failed += 1
            print(f"Skipping {midi_file}: {exc}")

    if not segments:
        raise RuntimeError("No token sequences were created. Check MIDI files and token settings.")

    arr = np.asarray(segments, dtype=np.int64)

    # Use a fixed seed so the token train/test split is reproducible.
    train, test = train_test_split(
        arr,
        test_size=0.2,
        random_state=SEED,
        shuffle=True,
    )

    np.save(PROCESSED_TOKENS_DIR / "train_tokens.npy", train)
    np.save(PROCESSED_TOKENS_DIR / "test_tokens.npy", test)

    print(f"Saved train_tokens.npy: {train.shape}")
    print(f"Saved test_tokens.npy: {test.shape}")
    print(f"Failed files: {failed}")
    print(f"Vocab size: {len(token_to_id)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_files", type=int, default=None, help="Optional file limit for quick testing.")

    args = parser.parse_args()

    main(max_files=args.max_files)