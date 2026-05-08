from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_MIDI_DIR = DATA_DIR / "raw_midi"
TASK1_SINGLE_GENRE_DIR = RAW_MIDI_DIR / "task1_single_genre"
PROCESSED_PIANOROLL_DIR = DATA_DIR / "processed_pianoroll"
PROCESSED_TOKENS_DIR = DATA_DIR / "processed_tokens"

OUTPUT_DIR = ROOT_DIR / "outputs"
BASELINE_DIR = OUTPUT_DIR / "baselines"
TASK1_DIR = OUTPUT_DIR / "task1_autoencoder"
TASK2_DIR = OUTPUT_DIR / "task2_vae"
TASK3_DIR = OUTPUT_DIR / "task3_transformer"
TASK4_DIR = OUTPUT_DIR / "task4_rlhf"
PLOTS_DIR = OUTPUT_DIR / "plots"
METRICS_DIR = OUTPUT_DIR / "metrics"
SURVEY_DIR = OUTPUT_DIR / "survey_results"
FINAL_SAMPLE_DIR = OUTPUT_DIR / "final_submission_samples"

# Reproducibility
SEED = 42

# Piano-roll settings for Task 1 and Task 2
N_PITCHES = 128
STEPS_PER_SECOND = 8
PIANOROLL_SEQ_LEN = 64
PIANOROLL_STRIDE = 64
MIN_ACTIVE_NOTES_PER_SEQUENCE = 3

# Token settings for Task 3 and Task 4
MIN_MIDI_PITCH = 21
MAX_MIDI_PITCH = 108
TOKEN_TIME_STEP_SECONDS = 0.05
MAX_TIME_SHIFT = 100
TOKEN_SEQ_LEN = 256
TOKEN_STRIDE = 128

# Model settings
AE_HIDDEN_DIM = 256
AE_LATENT_DIM = 64
VAE_HIDDEN_DIM = 256
VAE_LATENT_DIM = 64
TRANSFORMER_D_MODEL = 128
TRANSFORMER_NHEAD = 4
TRANSFORMER_NUM_LAYERS = 3
TRANSFORMER_DIM_FEEDFORWARD = 512
TRANSFORMER_DROPOUT = 0.1

# Training settings
BATCH_SIZE = 32
AE_EPOCHS = 30
VAE_EPOCHS = 30
TRANSFORMER_EPOCHS = 20
LEARNING_RATE = 1e-3
TRANSFORMER_LR = 3e-4
BETA = 0.001

# Generation settings
GENERATION_THRESHOLD = 0.35
AE_NOISE_STD = 0.25
TRANSFORMER_TEMPERATURE = 1.0
TRANSFORMER_TOP_K = 20

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def ensure_directories():
    dirs = [
        DATA_DIR,
        RAW_MIDI_DIR,
        PROCESSED_PIANOROLL_DIR,
        PROCESSED_TOKENS_DIR,
        OUTPUT_DIR,
        BASELINE_DIR / "random",
        BASELINE_DIR / "markov",
        TASK1_DIR / "generated_midis",
        TASK1_DIR / "plots",
        TASK1_DIR / "models",
        TASK2_DIR / "generated_midis",
        TASK2_DIR / "interpolations",
        TASK2_DIR / "plots",
        TASK2_DIR / "models",
        TASK3_DIR / "generated_midis",
        TASK3_DIR / "plots",
        TASK3_DIR / "models",
        TASK4_DIR / "before_tuning",
        TASK4_DIR / "after_tuning",
        TASK4_DIR / "reward_model",
        TASK4_DIR / "comparison",
        TASK4_DIR / "temp",
        PLOTS_DIR,
        METRICS_DIR,
        SURVEY_DIR,
        FINAL_SAMPLE_DIR,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
