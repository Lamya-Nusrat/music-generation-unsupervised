from pathlib import Path
import shutil

from config import TASK1_DIR, TASK2_DIR, TASK3_DIR, TASK4_DIR, FINAL_SAMPLE_DIR, ensure_directories


def copy_first(source_folder: Path, prefix: str, count: int, start_index: int):
    # Collect MIDI files from the given source folder.
    files = sorted(list(Path(source_folder).glob("*.mid")) + list(Path(source_folder).glob("*.midi")))

    copied = 0

    # Copy only the required number of files and rename them with an ordered prefix.
    for file in files[:count]:
        target = FINAL_SAMPLE_DIR / f"{start_index + copied:02d}_{prefix}_{file.name}"
        shutil.copy2(file, target)
        copied += 1

    return copied


def main():
    ensure_directories()

    # Remove previous final samples before creating a new final sample set.
    for old in FINAL_SAMPLE_DIR.glob("*.mid"):
        old.unlink()

    index = 1

    # Select a fixed number of generated samples from each task output folder.
    plan = [
        (TASK1_DIR / "generated_midis", "task1", 2),
        (TASK2_DIR / "generated_midis", "task2", 3),
        (TASK2_DIR / "interpolations", "vae_interpolation", 2),
        (TASK3_DIR / "generated_midis", "task3", 4),
        (TASK4_DIR / "after_tuning", "task4", 4),
    ]

    for folder, prefix, count in plan:
        copied = copy_first(folder, prefix, count, index)
        index += copied

    print(f"Copied {index - 1} MIDI files into {FINAL_SAMPLE_DIR}")
    print("Target count is 5 to 15. If fewer were copied, generate more samples first.")


if __name__ == "__main__":
    main()