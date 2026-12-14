# RubbleEar

**Detecting signs of life under building rubble from audio, trained on generative synthetic data**

Research prototype for evaluating synthetic-to-real audio classification under controlled conditions.
GenAI course project.

**Status (week 9, interim):** synthetic dataset generated (5,000 clips) · frozen-AST baseline trained and evaluated · real test set and further models in progress.

---

## Project Motivation
After a strike or earthquake, people trapped under rubble may signal by knocking, calling or breathing. These signals are weak, muffled and buried in heavy site noise, and authentic recordings of trapped victims are difficult to obtain for research. Current acoustic life detectors depend on a human operator's ear.

## Problem Statement
Given a 5 s audio clip (mono, 16 kHz) recorded at a collapse site, classify it into one of 5 classes:
`knocking` · `voice` · `breathing` · `coughing` · `noise_only`.

- **Positive (sign of life):** any of the first 4 classes
- **Negative:** `noise_only`

**Research question:** Can models trained on synthetic acoustic mixtures generalize to independently recorded human signals and noise under controlled obstruction and noise conditions, and how do model families compare?
**How it is answered:** every model is evaluated on the synthetic test set and on a real test set; the gap between the two is the measure of generalization.

## Datasets Used or Collected
| Source | Content | Use | License |
|---|---|---|---|
| AudioLDM (`cvssp/audioldm-m-full`, generated) | knocking, breathing, coughing | train / val / synthetic test | CC BY-NC-SA 4.0 |
| MMS-TTS (`facebook/mms-tts-heb`, `mms-tts-eng`, generated) | calls for help, Hebrew + English | train / val / synthetic test | CC BY-NC 4.0 |
| ESC-50 | background noise (folds 1–3 train, 4 val, 5 test) | mixing | CC BY-NC 3.0 |
| Own recordings (planned) | controlled real test, ~200 clips | test only | own |

Noise types held out for the test set only: helicopter, train, thunderstorm.

## Data Generation Methods
1. **Generate sources:** 400 source sounds, 100 per class (AudioLDM for knocking/breathing/coughing, TTS for voice)
2. **QC:** automatic silence/clipping checks + listening sample
3. **Obstruct:** low-pass filter + attenuation + synthetic reverb, by material (concrete, metal, wood) × depth (shallow, deep)
4. **Mix:** add ESC-50 site noise at SNR from +10 to −15 dB (relative to the clean source)
5. **Split by source:** all versions of one source stay in the same split

**Result:** 5,000 clips of 5 s · 1,000 per class · split 3,500 train / 750 val / 750 test.

## Models and Pipelines
| Model | Role | Status |
|---|---|---|
| Frozen AST (AudioSet) + logistic regression | baseline (pretrained, minimal change) | ✅ done |
| CNN on log-mel spectrogram | trained from scratch | planned |
| AST full fine-tuning | main comparison | planned |
| CLAP | zero-shot, supplementary | if time allows |

## Training Process and Parameters (baseline)
- AST `MIT/ast-finetuned-audioset-10-10-0.4593`, frozen; one 768-d embedding per clip (mean of last hidden layer)
- Head: StandardScaler + LogisticRegression (`class_weight='balanced'`, `max_iter=3000`)
- Decision threshold for sign of life chosen on **validation only**: highest threshold keeping recall ≥ 0.90 (→ 0.9)

## Metrics
- **5-class:** macro-F1, accuracy
- **Sign of life (binary, thresholded):** recall, miss rate, false-alarm rate
- **Robustness:** by SNR, obstruction, seen vs. unseen noise types

## Results (baseline, synthetic test)
| Set | Clips | Macro-F1 | Recall | Miss rate | False-alarm rate |
|---|---|---|---|---|---|
| Validation | 750 | 0.618 | 0.902 | 0.098 | 0.333 |
| Test – seen noise | 306 | 0.574 | 0.957 | 0.043 | 0.538 |
| Test – unseen noise | 444 | 0.534 | 0.965 | 0.035 | 0.551 |
| Test – all | 750 | 0.552 | 0.962 | 0.038 | 0.547 |

Main findings: breathing is the hardest class (F1 0.40); noise such as train, thunderstorm and rain is mistaken for life; recall barely depends on SNR, which suggests a shortcut through generation or filter artifacts. Details in `slides/` and `results/`.

## How to Run
1. Open `code/01_generate_data.ipynb` in Google Colab (T4 GPU), run top to bottom → data in `MyDrive/RubbleEar_data`
2. Open `code/02_baseline_ast.ipynb`, run top to bottom → metrics in `results/`, figures in `figures/`

## Repository Structure
```
RubbleEar/
├── slides/     # proposal and interim presentations (PPT + PDF)
├── code/       # Colab notebooks: 01 data generation, 02 baseline
├── data/       # metadata CSVs (audio is stored on Google Drive)
├── results/    # metrics and error lists (CSV)
├── visuals/    # EDA and results figures
├── requirements.txt
└── README.md
```

## Team Members
- Hila Paz Cagnart
- Maor Sabatani
- Avshalom Habany
