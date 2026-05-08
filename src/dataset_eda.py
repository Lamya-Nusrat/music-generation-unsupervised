from pathlib import Path
import numpy as np
import pretty_midi
import matplotlib.pyplot as plt

from config import RAW_MIDI_DIR, PLOTS_DIR, ensure_directories
from midi_utils import find_midi_files


def analyze_midi_files():
    ensure_directories()

    # Load all MIDI files from the raw dataset folder.
    midi_files = find_midi_files(RAW_MIDI_DIR)

    if len(midi_files) == 0:
        raise RuntimeError(f"No MIDI files found in {RAW_MIDI_DIR}")

    durations = []
    pitch_counts = np.zeros(128, dtype=np.int64)
    note_counts = []
    failed = 0

    for midi_path in midi_files:
        try:
            midi = pretty_midi.PrettyMIDI(str(midi_path))
            durations.append(midi.get_end_time())

            # Collect notes across all instruments in the MIDI file.
            notes = []
            for instrument in midi.instruments:
                notes.extend(instrument.notes)

            note_counts.append(len(notes))

            # Count how often each MIDI pitch appears in the dataset.
            for note in notes:
                if 0 <= note.pitch < 128:
                    pitch_counts[note.pitch] += 1

        except Exception as exc:
            failed += 1
            print(f"Failed to read {midi_path}: {exc}")

    durations = np.array(durations, dtype=np.float32)
    note_counts = np.array(note_counts, dtype=np.int32)

    print(f"Total MIDI files analyzed: {len(durations)}")
    print(f"Failed files: {failed}")
    print(f"Average duration: {durations.mean():.2f} seconds")
    print(f"Median duration: {np.median(durations):.2f} seconds")
    print(f"Average note count: {note_counts.mean():.2f}")
    print(f"Median note count: {np.median(note_counts):.2f}")

    plot_duration_histogram(durations)
    plot_drum_hit_distribution(pitch_counts)
    save_summary(durations, note_counts, failed)


def plot_duration_histogram(durations):
    output_path = PLOTS_DIR / "dataset_duration_histogram.png"

    plt.figure(figsize=(8, 5))
    plt.hist(durations, bins=30)
    plt.xlabel("MIDI duration in seconds")
    plt.ylabel("Number of files")
    plt.title("Groove MIDI Dataset Duration Distribution")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

    print(f"Saved {output_path}")


def plot_drum_hit_distribution(pitch_counts):
    output_path = PLOTS_DIR / "dataset_drum_hit_distribution.png"

    # Plot only pitches that appear at least once.
    active_pitches = np.where(pitch_counts > 0)[0]
    active_counts = pitch_counts[active_pitches]

    plt.figure(figsize=(10, 5))
    plt.bar(active_pitches, active_counts)
    plt.xlabel("MIDI pitch / drum instrument number")
    plt.ylabel("Number of note events")
    plt.title("Groove MIDI Drum-Hit Distribution")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

    print(f"Saved {output_path}")


def save_summary(durations, note_counts, failed):
    output_path = PLOTS_DIR / "dataset_eda_summary.txt"

    # Save key dataset statistics for reporting.
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("Dataset EDA Summary\n")
        f.write("===================\n")
        f.write(f"Total MIDI files analyzed: {len(durations)}\n")
        f.write(f"Failed files: {failed}\n")
        f.write(f"Average duration: {durations.mean():.2f} seconds\n")
        f.write(f"Median duration: {np.median(durations):.2f} seconds\n")
        f.write(f"Minimum duration: {durations.min():.2f} seconds\n")
        f.write(f"Maximum duration: {durations.max():.2f} seconds\n")
        f.write(f"Average note count: {note_counts.mean():.2f}\n")
        f.write(f"Median note count: {np.median(note_counts):.2f}\n")
        f.write(f"Minimum note count: {note_counts.min()}\n")
        f.write(f"Maximum note count: {note_counts.max()}\n")

    print(f"Saved {output_path}")


if __name__ == "__main__":
    analyze_midi_files()