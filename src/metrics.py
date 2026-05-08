from pathlib import Path
import numpy as np
import pretty_midi

from config import STEPS_PER_SECOND, N_PITCHES


def piano_roll_pitch_class_histogram(roll: np.ndarray):
    """12-class pitch histogram from piano-roll, aligned with the assignment metric."""
    counts = np.zeros(12, dtype=np.float32)

    # Sum note activity for each MIDI pitch, then map pitches into 12 pitch classes.
    pitch_counts = roll.sum(axis=0)
    for pitch, count in enumerate(pitch_counts):
        counts[pitch % 12] += count

    total = counts.sum()

    # Return zeros if the roll contains no active notes.
    if total <= 0:
        return counts

    return counts / total


def midi_to_roll(midi_path: Path, fs: int = STEPS_PER_SECOND):
    """
    Drum-friendly MIDI-to-roll conversion for evaluation.

    Note events are placed directly into the piano-roll grid so short drum hits
    are preserved during metric calculation.
    """
    midi = pretty_midi.PrettyMIDI(str(midi_path))

    # Ensure at least a small positive duration for empty or very short files.
    end_time = max(float(midi.get_end_time()), 0.1)
    n_steps = max(int(np.ceil(end_time * fs)) + 1, 1)

    roll = np.zeros((n_steps, N_PITCHES), dtype=np.float32)

    for instrument in midi.instruments:
        for note in instrument.notes:
            pitch = int(note.pitch)

            if 0 <= pitch < N_PITCHES:
                start_step = int(round(note.start * fs))
                end_step = int(round(note.end * fs))

                # Keep very short notes active for at least one time step.
                if end_step <= start_step:
                    end_step = start_step + 1

                # Clamp note positions to the piano-roll boundary.
                start_step = max(0, min(start_step, n_steps - 1))
                end_step = max(start_step + 1, min(end_step, n_steps))

                roll[start_step:end_step, pitch] = 1.0

    return roll


def pitch_class_distance(reference_hist, generated_hist):
    # L1 distance between reference and generated pitch-class distributions.
    return float(np.sum(np.abs(reference_hist - generated_hist)))


def rhythm_diversity_from_roll(roll: np.ndarray):
    durations = []

    # Extract note durations by scanning each pitch over time.
    for pitch in range(roll.shape[1]):
        active = False
        start = 0

        for t in range(roll.shape[0]):
            if roll[t, pitch] == 1 and not active:
                active = True
                start = t
            elif roll[t, pitch] == 0 and active:
                durations.append(t - start)
                active = False

        if active:
            durations.append(roll.shape[0] - start)

    if not durations:
        return 0.0

    # Higher value means the output contains more varied note lengths.
    return float(len(set(durations)) / len(durations))


def repetition_ratio_from_roll(roll: np.ndarray, pattern_length: int = 4):
    if roll.shape[0] < pattern_length:
        return 0.0

    patterns = []

    # Compare repeated patterns using flattened 4-step piano-roll windows.
    for start in range(0, roll.shape[0] - pattern_length + 1):
        patterns.append(tuple(roll[start:start + pattern_length].flatten().astype(np.int8)))

    if not patterns:
        return 0.0

    repeated = len(patterns) - len(set(patterns))
    return float(repeated / len(patterns))


def note_density_from_roll(roll: np.ndarray):
    # Active roll cells per second.
    duration_seconds = max(roll.shape[0] / STEPS_PER_SECOND, 1e-6)
    active_notes = float(roll.sum())

    return active_notes / duration_seconds


def evaluate_midi_file(midi_path: Path, reference_hist):
    # Convert MIDI to piano-roll and compute all evaluation metrics.
    roll = midi_to_roll(midi_path)
    hist = piano_roll_pitch_class_histogram(roll)

    return {
        "file": str(midi_path),
        "pitch_class_distance": pitch_class_distance(reference_hist, hist),
        "rhythm_diversity": rhythm_diversity_from_roll(roll),
        "repetition_ratio": repetition_ratio_from_roll(roll),
        "note_density": note_density_from_roll(roll),
        "num_active_roll_cells": float(roll.sum()),
    }