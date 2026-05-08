from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from config import METRICS_DIR, PLOTS_DIR, TASK4_DIR, ensure_directories


def plot_bar(df, metric, ylabel, title, output_name):
    # Skip plotting if the requested metric is not available.
    if metric not in df.columns:
        return

    # Remove models that do not have a value for this metric.
    plot_df = df.dropna(subset=[metric])
    if plot_df.empty:
        return

    plt.figure()
    plt.bar(plot_df["model"], plot_df[metric])
    plt.xticks(rotation=30, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()

    out = PLOTS_DIR / output_name
    plt.savefig(out, bbox_inches="tight")
    plt.close()

    print(f"Saved {out}")


def plot_reward_history():
    path = TASK4_DIR / "comparison" / "reward_history.csv"

    # Task 4 reward history is optional, so skip if the file does not exist.
    if not path.exists():
        return

    df = pd.read_csv(path)

    # Plot only if the required reward history columns are present.
    if "step" not in df.columns or "avg_predicted_reward" not in df.columns:
        return

    plt.figure()
    plt.plot(df["step"], df["avg_predicted_reward"])
    plt.xlabel("RLHF step")
    plt.ylabel("Average predicted reward")
    plt.title("Task 4 Reward History")

    out = PLOTS_DIR / "task4_reward_history.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()

    print(f"Saved {out}")


def main():
    ensure_directories()

    # Metrics must be generated before plotting.
    summary_path = METRICS_DIR / "evaluation_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError("Run src/evaluate_all.py before plotting metrics.")

    df = pd.read_csv(summary_path)

    # Generate one bar chart for each available evaluation metric.
    plot_bar(
        df,
        "pitch_class_distance",
        "Distance, lower is better",
        "Pitch-Class Histogram Distance",
        "metric_pitch_class_distance.png",
    )

    plot_bar(
        df,
        "rhythm_diversity",
        "Diversity, higher is better",
        "Rhythm Diversity",
        "metric_rhythm_diversity.png",
    )

    plot_bar(
        df,
        "repetition_ratio",
        "Ratio, lower is usually better",
        "Repetition Ratio",
        "metric_repetition_ratio.png",
    )

    plot_bar(
        df,
        "human_score",
        "Score, higher is better",
        "Human Listening Score",
        "metric_human_score.png",
    )

    plot_bar(
        df,
        "perplexity",
        "Perplexity, lower is better",
        "Transformer Perplexity",
        "metric_perplexity.png",
    )

    plot_reward_history()


if __name__ == "__main__":
    main()