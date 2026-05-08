from pathlib import Path
import numpy as np
import pandas as pd

from config import (
    PROCESSED_PIANOROLL_DIR,
    BASELINE_DIR,
    TASK1_DIR,
    TASK2_DIR,
    TASK3_DIR,
    TASK4_DIR,
    METRICS_DIR,
    ensure_directories,
)
from metrics import piano_roll_pitch_class_histogram, evaluate_midi_file


def aggregate_reference_histogram():
    # Build the reference pitch-class distribution from the training piano-roll data.
    train = np.load(PROCESSED_PIANOROLL_DIR / "train_pianoroll.npy")
    flat = train.reshape(-1, train.shape[-1])
    return piano_roll_pitch_class_histogram(flat)


def midi_files(folder: Path):
    # Return all MIDI files from a folder, if the folder exists.
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(list(folder.glob("*.mid")) + list(folder.glob("*.midi")))


def load_human_scores():
    # Search for the available human score file in expected locations.
    candidates = [
        Path("outputs/survey_results/human_scores_final.csv"),
        Path("outputs/survey_results/human_scores_train.csv"),
        Path("outputs/survey_results/human_scores.csv"),
    ]

    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)

            # Use overall scores only when the required columns are present.
            if "model" in df.columns and "overall_score" in df.columns:
                return (
                    df.groupby("model", as_index=False)["overall_score"]
                    .mean()
                    .rename(columns={"overall_score": "human_score"})
                )

    return pd.DataFrame(columns=["model", "human_score"])


def main():
    ensure_directories()

    # Reference histogram is used to compare generated MIDI files against the training data.
    reference_hist = aggregate_reference_histogram()

    # Each model name is mapped to the folder containing its generated MIDI files.
    model_folders = {
        "Random": BASELINE_DIR / "random",
        "Markov": BASELINE_DIR / "markov",
        "LSTM_Autoencoder": TASK1_DIR / "generated_midis",
        "VAE": TASK2_DIR / "generated_midis",
        "VAE_Interpolation": TASK2_DIR / "interpolations",
        "Transformer": TASK3_DIR / "generated_midis",
        "Transformer_Before": TASK4_DIR / "before_tuning",
        "RLHF_Transformer": TASK4_DIR / "after_tuning",
    }

    rows = []

    # Evaluate every generated MIDI file found in the model output folders.
    for model_name, folder in model_folders.items():
        for midi_path in midi_files(folder):
            try:
                row = evaluate_midi_file(midi_path, reference_hist)
                row["model"] = model_name
                rows.append(row)
            except Exception as exc:
                print(f"Could not evaluate {midi_path}: {exc}")

    per_file = pd.DataFrame(rows)

    # Save detailed metrics for each individual MIDI file.
    per_file_path = METRICS_DIR / "evaluation_per_file.csv"
    per_file.to_csv(per_file_path, index=False)
    print(f"Saved {per_file_path}")

    if len(per_file) == 0:
        print("No MIDI files found to evaluate.")
        return

    # Average per-file metrics to create one summary row per model.
    summary = per_file.groupby("model", as_index=False).mean(numeric_only=True)

    # Add Transformer perplexity from the training summary when available.
    summary["perplexity"] = np.nan
    transformer_summary_path = TASK3_DIR / "transformer_training_summary.csv"

    if transformer_summary_path.exists():
        transformer_summary = pd.read_csv(transformer_summary_path)

        if "test_perplexity" in transformer_summary.columns and len(transformer_summary) > 0:
            test_perplexity = float(transformer_summary["test_perplexity"].iloc[-1])
            summary.loc[summary["model"] == "Transformer", "perplexity"] = test_perplexity
            summary.loc[summary["model"] == "Transformer_Before", "perplexity"] = test_perplexity

    # Merge manual listening scores with automatic metrics when available.
    human = load_human_scores()

    if len(human) > 0:
        summary = summary.merge(human, on="model", how="left")
    else:
        summary["human_score"] = np.nan

    summary_path = METRICS_DIR / "evaluation_summary.csv"
    summary.to_csv(summary_path, index=False)

    print(f"Saved {summary_path}")
    print(summary)


if __name__ == "__main__":
    main()