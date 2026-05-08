from pathlib import Path
import pandas as pd

from config import SURVEY_DIR, ensure_directories


def analyze_file(path: Path):
    # Load one survey result CSV file.
    df = pd.read_csv(path)

    # Use only the score columns that are present in the file.
    score_cols = [
        c for c in ["melody_score", "rhythm_score", "pleasantness_score", "overall_score"]
        if c in df.columns
    ]

    # A valid survey file must contain model names and at least one score column.
    if "model" not in df.columns or not score_cols:
        print(f"Skipping {path}: expected model and score columns.")
        return

    # Compute the average score for each model.
    summary = df.groupby("model", as_index=False)[score_cols].mean()

    # Save the summary next to the original survey file.
    out = SURVEY_DIR / f"{path.stem}_summary.csv"
    summary.to_csv(out, index=False)

    print(f"Saved {out}")
    print(summary)


def main():
    ensure_directories()

    # Analyze all human score CSV files in the survey results folder.
    files = sorted(SURVEY_DIR.glob("human_scores*.csv"))

    if not files:
        print("No survey CSV found. Expected outputs/survey_results/human_scores_train.csv or human_scores_final.csv")
        return

    for path in files:
        # Avoid summarizing already-generated summary files.
        if path.name.endswith("_summary.csv"):
            continue

        analyze_file(path)


if __name__ == "__main__":
    main()