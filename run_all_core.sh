#!/usr/bin/env bash
set -e
python src/preprocess_pianoroll.py --max_files 200
python src/preprocess_tokens.py --max_files 200
python src/baselines.py
python src/train_ae.py
python src/generate_ae.py
python src/train_vae.py
python src/generate_vae.py
python src/interpolate_vae.py
python src/train_transformer.py
python src/generate_transformer.py --num_samples 10
python src/evaluate_all.py
python src/plot_metrics.py
python src/copy_final_samples.py
