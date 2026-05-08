# Unsupervised Neural Network for Multi-Style Drum Pattern Generation

This project implements an unsupervised symbolic music generation pipeline for multi-style drum pattern generation using the MIDI-only version of the Groove MIDI Dataset. Although the broad project theme is music generation, Groove MIDI is a drum-performance dataset, so this implementation focuses on expressive rhythm and drum-pattern generation rather than full melodic song generation.

The project includes two non-neural baseline models, an LSTM Autoencoder, a Variational Autoencoder, and a Transformer-based drum-pattern generator. The generated outputs are valid MIDI drum-pattern files.

---

## Project Scope

The original project direction was unsupervised neural music generation. This implementation adapts that theme to the Groove MIDI Dataset, which contains human drum performances. Therefore, MIDI pitch values are treated as drum instruments such as kick, snare, hi-hat, toms, and cymbals rather than melodic notes.

Because of this dataset choice, the project focuses on:

- drum-pattern generation;
- rhythm and groove variation;
- drum-hit distribution;
- repetition and timing structure;
- valid MIDI drum sample generation.

---

## Project Structure

```text
music-generation-unsupervised/
├── data/
│   ├── raw_midi/
│   │   ├── task1_single_genre/
│   │   └── other_groove_midis/
│   ├── processed_pianoroll/
│   └── processed_tokens/
├── outputs/
│   ├── baselines/
│   │   ├── markov/
│   │   └── random/
│   ├── final_submission_samples/
│   ├── metrics/
│   ├── plots/
│   ├── survey_results/
│   ├── task1_autoencoder/
│   ├── task2_vae/
│   └── task3_transformer/
├── src/
│   ├── baselines.py
│   ├── config.py
│   ├── copy_final_samples.py
│   ├── dataset_eda.py
│   ├── evaluate_all.py
│   ├── generate_ae.py
│   ├── generate_transformer.py
│   ├── generate_vae.py
│   ├── interpolate_vae.py
│   ├── metrics.py
│   ├── midi_utils.py
│   ├── model_ae.py
│   ├── model_transformer.py
│   ├── model_vae.py
│   ├── plot_metrics.py
│   ├── preprocess_pianoroll.py
│   ├── preprocess_tokens.py
│   ├── seed_utils.py
│   ├── train_ae.py
│   ├── train_transformer.py
│   └── train_vae.py
├── README.md
├── requirements.txt
├── run_all_core.sh
└── .gitignore
```

---

## Dataset

This project uses the MIDI-only version of the Groove MIDI Dataset.

Dataset type:

```text
Groove MIDI Dataset
Jazz / Drums / Rhythm
MIDI-only version
```

The dataset contains human drum performance MIDI files. Therefore, MIDI pitch values represent drum instruments instead of melodic piano notes.

Although the original project theme is broad music generation, this implementation uses Groove MIDI to focus on multi-style drum and rhythm pattern generation. In this setting, diversity is interpreted as variation across groove, rhythm, and drumming styles rather than full multi-instrument genre classes.

Raw MIDI files are placed in:

```text
data/raw_midi/
```

For Task 1, a single-style subset is placed in:

```text
data/raw_midi/task1_single_genre/
```

For Tasks 2 and 3, the broader Groove MIDI dataset is used to learn more varied drum and rhythm patterns.

---

## Installation

Create a virtual environment:

```powershell
py -3.12 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Usage

### 1. Preprocess MIDI Files

```powershell
python src/preprocess_pianoroll.py
python src/preprocess_tokens.py
```

This creates piano-roll data for the Autoencoder and VAE models, and token sequences for the Transformer model.

Processed files are saved in:

```text
data/processed_pianoroll/
data/processed_tokens/
```

---

### 2. Generate Baseline Outputs

```powershell
python src/baselines.py
```

This generates baseline MIDI samples in:

```text
outputs/baselines/random/
outputs/baselines/markov/
```

Implemented baselines:

- Random Note Generator
- Markov Chain Music Model

---

### 3. Task 1: LSTM Autoencoder

Train the Autoencoder:

```powershell
python src/train_ae.py
```

Generate MIDI samples:

```powershell
python src/generate_ae.py --min_note_events 80
```

Outputs are saved in:

```text
outputs/task1_autoencoder/
```

This folder contains:

```text
generated_midis/
models/ae.pt
plots/ae_training_loss.png
ae_training_history.csv
```

Task 1 uses the single-style `task1_single_genre` subset.

---

### 4. Task 2: Variational Autoencoder

Train the VAE:

```powershell
python src/train_vae.py
```

Generate VAE samples:

```powershell
python src/generate_vae.py --min_note_events 80
```

Generate latent interpolation samples:

```powershell
python src/interpolate_vae.py --num_steps 8 --min_note_events 80
```

Outputs are saved in:

```text
outputs/task2_vae/
```

This folder contains:

```text
generated_midis/
interpolations/
models/vae.pt
plots/vae_training_loss.png
vae_training_history.csv
```

Task 2 uses the broader Groove MIDI dataset for diverse drum-pattern generation. Since Groove MIDI is a drum dataset, the VAE output diversity is interpreted as variation across drum, groove, and rhythm styles rather than full melodic genres.

---

### 5. Task 3: Transformer-Based Generator

Train the Transformer:

```powershell
python src/train_transformer.py
```

Generate Transformer MIDI samples:

```powershell
python src/generate_transformer.py
```

Outputs are saved in:

```text
outputs/task3_transformer/
```

This folder contains:

```text
generated_midis/
models/transformer.pt
plots/transformer_cross_entropy.png
plots/transformer_perplexity.png
transformer_training_history.csv
transformer_training_summary.csv
```

Task 3 uses tokenized MIDI event sequences and trains an autoregressive Transformer for longer drum-pattern generation.

---

### 6. Evaluation and Plots

Run evaluation:

```powershell
python src/evaluate_all.py
```

Generate metric plots:

```powershell
python src/plot_metrics.py
```

Copy final selected MIDI samples:

```powershell
python src/copy_final_samples.py
```

Evaluation outputs are saved in:

```text
outputs/metrics/
outputs/plots/
outputs/final_submission_samples/
```

---

### 7. Dataset EDA

Run:

```powershell
python src/dataset_eda.py
```

This generates:

```text
outputs/plots/dataset_duration_histogram.png
outputs/plots/dataset_drum_hit_distribution.png
outputs/plots/dataset_eda_summary.txt
```

---

## Run Full Core Pipeline

The main pipeline can also be run using:

```bash
bash run_all_core.sh
```

On Windows, this can be run using Git Bash or WSL. Alternatively, the individual PowerShell commands in the Usage section can be run step by step.

---

## Implemented Models

### Random Note Generator Baseline

A naive baseline that generates random drum MIDI events. It is used as a lower-bound comparison.

### Markov Chain Music Model Baseline

A statistical baseline that learns local transition probabilities between MIDI events and generates new drum patterns by sampling from the learned transition matrix. It captures short-range transitions but does not model long-term musical structure.

### Task 1: LSTM Autoencoder

The LSTM Autoencoder learns to reconstruct fixed-length drum piano-roll sequences from a single-style subset. The encoder compresses an input sequence into a latent vector, and the decoder reconstructs the original sequence. After training, the model is used to generate short drum-pattern MIDI samples.

### Task 2: Variational Autoencoder

The VAE learns a probabilistic latent space using reconstruction loss and KL-divergence loss. New drum patterns are generated by sampling latent vectors and decoding them into piano-roll sequences. A latent interpolation experiment is also included. Because Groove MIDI is drum-based, Task 2 is framed as diverse drum/rhythm style generation rather than full melodic multi-genre song generation.

### Task 3: Transformer-Based Generator

The Transformer model is trained on tokenized MIDI event sequences. It learns next-token prediction and generates new drum-pattern sequences autoregressively. Perplexity is used to evaluate its sequence modeling performance.

---

## Evaluation Metrics

The following metrics are used:

| Metric | Description |
|---|---|
| Pitch-class distance | Compares generated and reference 12-bin pitch-class distributions. For Groove MIDI, this is used as a rough proxy for drum-hit distribution, but it does not fully distinguish all 128 MIDI drum instruments. Lower is better. |
| Rhythm diversity | Measures the fraction of unique note durations. Higher values indicate more rhythmic variation. |
| Repetition ratio | Measures repeated 4-gram pitch/event patterns. Lower values usually indicate less excessive repetition. |
| Note density | Measures average note activity in generated MIDI outputs. |
| Active roll cells | Counts active cells in generated piano-roll outputs. |
| Perplexity | Used only for Transformer sequence modeling evaluation. Lower is better. |
| Human score | Manual 1 to 5 listening score based on rhythm coherence, timing stability, repetition/variation balance, and pleasantness. |

Metric values should be interpreted together rather than individually. For example, a low pitch-class distance or low repetition ratio does not automatically mean that a generated sample is more musical. Random and Markov outputs can match simple global statistics while still lacking expressive long-term rhythmic structure.

---

## Results

Automatic metrics are saved in:

```text
outputs/metrics/evaluation_summary.csv
```

Report-ready metrics with human scores are saved in:

```text
outputs/metrics/evaluation_summary_with_human_scores.csv
```

| Model | Pitch-Class Distance | Rhythm Diversity | Repetition Ratio | Note Density | Active Cells | Perplexity | Human Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM Autoencoder | 1.323 | 0.013 | 0.177 | 9.846 | 80.0 | -- | 4.4 |
| Markov | 0.316 | 0.067 | 0.013 | 7.798 | 63.0 | -- | 4.2 |
| Random | 0.264 | 0.059 | 0.007 | 7.878 | 63.4 | -- | 3.6 |
| Transformer | 0.855 | 0.068 | 0.095 | 7.727 | 76.3 | 2.471 | 3.2 |
| VAE | 0.853 | 0.013 | 0.736 | 9.846 | 80.0 | -- | 3.6 |
| VAE Interpolation | 1.120 | 0.013 | 0.835 | 9.846 | 80.0 | -- | -- |

The Transformer is the only model with a perplexity value because it is trained as an autoregressive token model. The Autoencoder and VAE are trained using reconstruction-based objectives, so perplexity is not directly comparable for those models.

---

## Human Listening Evaluation

A small manual listening evaluation was conducted with five participants.

Each participant listened to one generated drum-pattern sample from each main model or baseline and rated it from 1 to 5.

Rating criteria:

- Rhythm coherence
- Timing stability
- Repetition and variation balance
- Overall pleasantness

Raw survey scores are stored in:

```text
outputs/survey_results/human_scores_final.csv
```

VAE interpolation was evaluated using quantitative metrics but was not included in the manual listening survey.

---

## Final Generated MIDI Samples

Final selected MIDI samples are stored in:

```text
outputs/final_submission_samples/
```

The folder contains 11 generated MIDI files. Each final MIDI file was verified to contain:

```text
At least 50 note events
At least 5 seconds duration
```

Generated MIDI samples are also available in the task-specific output folders:

```text
outputs/task1_autoencoder/generated_midis/
outputs/task2_vae/generated_midis/
outputs/task2_vae/interpolations/
outputs/task3_transformer/generated_midis/
outputs/baselines/random/
outputs/baselines/markov/
```

---

## Reproducibility

The project uses fixed random seeds through:

```text
src/seed_utils.py
```

All core outputs can be regenerated using the commands listed in the Usage section. The full pipeline can also be run through:

```bash
bash run_all_core.sh
```

---

## Final Generated MIDI Samples

The final selected MIDI samples are available in Google Drive:

Google Drive link: https://drive.google.com/drive/folders/1Rlxnx77yrlDPMRak1Xg_MT3tHLtORFUU?usp=drive_link

The folder contains 11 generated MIDI files. Each file was verified to contain at least 50 note events and at least 5 seconds of duration.