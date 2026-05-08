from pathlib import Path
import json
import numpy as np
import pretty_midi

from config import (
    N_PITCHES,
    STEPS_PER_SECOND,
    PIANOROLL_SEQ_LEN,
    PIANOROLL_STRIDE,
    MIN_ACTIVE_NOTES_PER_SEQUENCE,
    MIN_MIDI_PITCH,
    MAX_MIDI_PITCH,
    TOKEN_TIME_STEP_SECONDS,
    MAX_TIME_SHIFT,
)


def find_midi_files(directory: Path):
    directory = Path(directory)
    if not directory.exists():
        return []

    # Search recursively for MIDI files with common MIDI extensions.
    files = list(directory.rglob("*.mid")) + list(directory.rglob("*.midi"))
    return sorted(set(files))


def load_midi(midi_path: Path):
    return pretty_midi.PrettyMIDI(str(midi_path))


def midi_to_piano_roll(midi_path: Path, fs: int = STEPS_PER_SECOND):
    """
    Convert MIDI to a binary piano-roll array of shape [time, 128].

    Groove MIDI is drum-based. Drum hits are often very short, so using
    pretty_midi.get_piano_roll() can miss events at low frame rates.
    This version directly places each note event into the time grid.
    """
    midi = load_midi(midi_path)
    end_time = max(float(midi.get_end_time()), 0.1)
    n_steps = max(int(np.ceil(end_time * fs)) + 1, 1)

    roll = np.zeros((n_steps, N_PITCHES), dtype=np.float32)

    for instrument in midi.instruments:
        for note in instrument.notes:
            pitch = int(note.pitch)

            if 0 <= pitch < N_PITCHES:
                start_step = int(round(note.start * fs))
                end_step = int(round(note.end * fs))

                # Keep very short drum hits active for at least one frame.
                if end_step <= start_step:
                    end_step = start_step + 1

                # Clamp note positions so they stay inside the piano-roll boundary.
                start_step = max(0, min(start_step, n_steps - 1))
                end_step = max(start_step + 1, min(end_step, n_steps))

                roll[start_step:end_step, pitch] = 1.0

    return roll


def segment_piano_roll(
    roll: np.ndarray,
    seq_len: int = PIANOROLL_SEQ_LEN,
    stride: int = PIANOROLL_STRIDE,
    min_active_notes: int = MIN_ACTIVE_NOTES_PER_SEQUENCE,
):
    """
    Split a piano-roll into fixed-length windows.

    Groove MIDI contains many short drum fills. If a file is shorter than
    seq_len, it is padded instead of discarded.
    """
    if roll is None or roll.size == 0:
        return []

    # Skip sequences with too little note activity.
    if roll.sum() < min_active_notes:
        return []

    # Pad short clips into one fixed-length sequence.
    if roll.shape[0] < seq_len:
        padded = np.zeros((seq_len, N_PITCHES), dtype=np.float32)
        time_steps = min(roll.shape[0], seq_len)
        padded[:time_steps, :] = roll[:time_steps, :]
        return [padded]

    sequences = []

    # Create overlapping fixed-length windows from longer piano-rolls.
    for start in range(0, roll.shape[0] - seq_len + 1, stride):
        seq = roll[start:start + seq_len]

        if seq.shape == (seq_len, N_PITCHES) and seq.sum() >= min_active_notes:
            sequences.append(seq.astype(np.float32))

    # Keep the final leftover part if it contains enough drum hits.
    last_start = ((roll.shape[0] - 1) // stride) * stride
    if last_start < roll.shape[0] and last_start + seq_len > roll.shape[0]:
        tail = roll[last_start:]
        if tail.sum() >= min_active_notes:
            padded = np.zeros((seq_len, N_PITCHES), dtype=np.float32)
            time_steps = min(tail.shape[0], seq_len)
            padded[:time_steps, :] = tail[:time_steps, :]
            sequences.append(padded)

    return sequences


def piano_roll_to_midi(
    piano_roll: np.ndarray,
    output_path: Path,
    fs: int = STEPS_PER_SECOND,
    velocity: int = 90,
):
    """Convert a binary/probability piano-roll [time, 128] into a MIDI file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    roll = np.asarray(piano_roll)

    if roll.ndim != 2:
        raise ValueError("piano_roll must have shape [time, pitch]")

    # If the pitch dimension is not 128, copy available pitches into a fixed-size roll.
    if roll.shape[1] != N_PITCHES:
        fixed = np.zeros((roll.shape[0], N_PITCHES), dtype=np.float32)
        cols = min(N_PITCHES, roll.shape[1])
        fixed[:, :cols] = roll[:, :cols]
        roll = fixed

    roll = (roll > 0).astype(np.int32)

    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0, is_drum=True, name="Generated Drums")

    # Convert continuous active regions in the roll into MIDI notes.
    for pitch in range(N_PITCHES):
        active = False
        start_time = 0.0

        for t in range(roll.shape[0]):
            on = roll[t, pitch] > 0

            if on and not active:
                active = True
                start_time = t / fs

            elif not on and active:
                end_time = t / fs

                if end_time > start_time:
                    instrument.notes.append(pretty_midi.Note(
                        velocity=velocity,
                        pitch=int(pitch),
                        start=float(start_time),
                        end=float(end_time),
                    ))

                active = False

        # Close any note that remains active at the end of the roll.
        if active:
            end_time = roll.shape[0] / fs

            if end_time > start_time:
                instrument.notes.append(pretty_midi.Note(
                    velocity=velocity,
                    pitch=int(pitch),
                    start=float(start_time),
                    end=float(end_time),
                ))

    midi.instruments.append(instrument)
    midi.write(str(output_path))


def build_fixed_vocab():
    # Build a fixed event vocabulary for Transformer tokenization.
    tokens = ["<PAD>", "<START>", "<END>", "<UNK>"]
    tokens += [f"TIME_SHIFT_{i}" for i in range(1, MAX_TIME_SHIFT + 1)]
    tokens += [f"NOTE_ON_{p}" for p in range(MIN_MIDI_PITCH, MAX_MIDI_PITCH + 1)]
    tokens += [f"NOTE_OFF_{p}" for p in range(MIN_MIDI_PITCH, MAX_MIDI_PITCH + 1)]

    token_to_id = {token: i for i, token in enumerate(tokens)}
    id_to_token = {i: token for token, i in token_to_id.items()}

    return token_to_id, id_to_token


def save_vocab(token_to_id, id_to_token, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Store vocabulary mappings as JSON for later training and generation.
    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "token_to_id": token_to_id,
            "id_to_token": {str(k): v for k, v in id_to_token.items()},
        }, f, indent=2)


def load_vocab(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    token_to_id = {str(k): int(v) for k, v in vocab["token_to_id"].items()}
    id_to_token = {int(k): str(v) for k, v in vocab["id_to_token"].items()}

    return token_to_id, id_to_token


def _emit_time_shift(tokens, shift_steps: int):
    # Break long time gaps into several valid TIME_SHIFT tokens.
    while shift_steps > 0:
        step = min(shift_steps, MAX_TIME_SHIFT)
        tokens.append(f"TIME_SHIFT_{step}")
        shift_steps -= step


def midi_to_event_tokens(midi_path: Path):
    """
    Tokenize a MIDI file into NOTE_ON, NOTE_OFF, and TIME_SHIFT tokens.

    This version includes drum instruments. The earlier version skipped
    instrument.is_drum, which is not suitable for the Groove MIDI Dataset.
    """
    midi = load_midi(midi_path)
    events = []

    for instrument in midi.instruments:
        for note in instrument.notes:
            pitch = int(note.pitch)

            if pitch < MIN_MIDI_PITCH or pitch > MAX_MIDI_PITCH:
                continue

            start_step = int(round(note.start / TOKEN_TIME_STEP_SECONDS))
            end_step = int(round(note.end / TOKEN_TIME_STEP_SECONDS))

            # Ensure every note has a positive duration in token time.
            if end_step <= start_step:
                end_step = start_step + 1

            events.append((start_step, 1, pitch))  # NOTE_ON
            events.append((end_step, 0, pitch))    # NOTE_OFF

    if not events:
        return []

    # NOTE_OFF before NOTE_ON at the same time reduces stuck notes.
    events.sort(key=lambda x: (x[0], x[1], x[2]))

    tokens = ["<START>"]
    current_step = 0

    for step, event_type, pitch in events:
        shift = max(0, step - current_step)

        if shift > 0:
            _emit_time_shift(tokens, shift)
            current_step = step

        if event_type == 1:
            tokens.append(f"NOTE_ON_{pitch}")
        else:
            tokens.append(f"NOTE_OFF_{pitch}")

    tokens.append("<END>")

    return tokens


def token_ids_to_tokens(token_ids, id_to_token):
    return [id_to_token.get(int(i), "<UNK>") for i in token_ids]


def tokens_to_midi(tokens, output_path: Path):
    """
    Convert event tokens back to MIDI.

    This must match the tokenizer used in midi_to_event_tokens(). It supports tokens:
    NOTE_ON_60, NOTE_OFF_60, TIME_SHIFT_10, <START>, <END>, <PAD>, <UNK>.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0, is_drum=True, name="Generated Drum Tokens")

    current_time = 0.0
    active_notes = {}

    for token in tokens:
        if token in {"<START>", "<PAD>", "<UNK>"}:
            continue

        if token == "<END>":
            break

        if token.startswith("TIME_SHIFT_"):
            try:
                steps = int(token.split("_")[-1])
                current_time += steps * TOKEN_TIME_STEP_SECONDS
            except ValueError:
                continue

        elif token.startswith("NOTE_ON_"):
            try:
                pitch = int(token.split("_")[-1])
            except ValueError:
                continue

            # Close an already-active note of the same pitch before starting another.
            if pitch in active_notes:
                start = active_notes[pitch]
                end = max(current_time, start + TOKEN_TIME_STEP_SECONDS)
                instrument.notes.append(pretty_midi.Note(velocity=90, pitch=pitch, start=start, end=end))

            active_notes[pitch] = current_time

        elif token.startswith("NOTE_OFF_"):
            try:
                pitch = int(token.split("_")[-1])
            except ValueError:
                continue

            # Finish the note only if a matching NOTE_ON exists.
            if pitch in active_notes:
                start = active_notes[pitch]
                end = max(current_time, start + TOKEN_TIME_STEP_SECONDS)
                instrument.notes.append(pretty_midi.Note(velocity=90, pitch=pitch, start=start, end=end))
                del active_notes[pitch]

    # Close any notes that were still active when token generation ended.
    for pitch, start in list(active_notes.items()):
        end = max(current_time, start + 0.25)
        instrument.notes.append(pretty_midi.Note(
            velocity=90,
            pitch=int(pitch),
            start=float(start),
            end=float(end),
        ))

    midi.instruments.append(instrument)
    midi.write(str(output_path))


def midi_features_for_reward(midi_path: Path):
    """Extract compact musical features for the Task 4 reward model."""
    try:
        midi = load_midi(midi_path)
    except Exception:
        return np.zeros(10, dtype=np.float32)

    notes = []

    for instrument in midi.instruments:
        notes.extend(instrument.notes)

    if len(notes) == 0:
        return np.zeros(10, dtype=np.float32)

    # Convert note attributes into arrays for feature calculation.
    pitches = np.array([n.pitch for n in notes], dtype=np.float32)
    durations = np.array([max(n.end - n.start, 1e-4) for n in notes], dtype=np.float32)
    starts = np.array([n.start for n in notes], dtype=np.float32)
    end_time = max(float(midi.get_end_time()), 1.0)

    # Build a normalized 12-bin pitch-class histogram.
    pitch_classes = (pitches.astype(int) % 12)
    pitch_hist = np.bincount(pitch_classes, minlength=12).astype(np.float32)
    pitch_hist = pitch_hist / max(float(pitch_hist.sum()), 1.0)

    note_density = len(notes) / end_time
    pitch_range = float(pitches.max() - pitches.min())
    avg_pitch = float(pitches.mean())
    avg_duration = float(durations.mean())
    duration_std = float(durations.std())
    duration_diversity = len(set(np.round(durations, 2))) / max(len(durations), 1)

    if len(starts) > 1:
        intervals = np.diff(np.sort(starts))
        onset_std = float(intervals.std())
        rhythm_stability = 1.0 / (1.0 + onset_std)
    else:
        rhythm_stability = 0.0

    repetition = estimate_pitch_repetition(pitches.astype(int))

    return np.array([
        note_density,
        pitch_range,
        avg_pitch,
        avg_duration,
        duration_std,
        duration_diversity,
        rhythm_stability,
        repetition,
        float(pitch_hist.max()),
        float(pitch_hist.std()),
    ], dtype=np.float32)


def estimate_pitch_repetition(pitches, pattern_length: int = 4):
    if len(pitches) < pattern_length + 1:
        return 0.0

    patterns = []

    # Count repeated pitch patterns using fixed-length pitch windows.
    for i in range(len(pitches) - pattern_length + 1):
        patterns.append(tuple(int(x) for x in pitches[i:i + pattern_length]))

    if not patterns:
        return 0.0

    repeated = len(patterns) - len(set(patterns))
    return repeated / len(patterns)