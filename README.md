# RubbleEar

**Detecting signs of life under building rubble from audio, trained on generative synthetic data**

Research prototype for evaluating synthetic-to-real audio classification under controlled conditions.
GenAI course project.

---

## Project Motivation
After a strike or earthquake, people trapped under rubble may signal by knocking, calling or breathing. These signals are weak, muffled and buried in heavy site noise, and authentic recordings of trapped victims are difficult to obtain for research. Current acoustic life detectors depend on a human operator's ear.

## Problem Statement
Given a 5 s audio clip recorded at a collapse site, classify it into one of 5 classes:
`knocking` · `voice` · `breathing/moaning` · `coughing` · `noise_only`.

- **Positive (sign of life):** any of the first 4 classes
- **Negative:** `noise_only`

**Research question:** Can models trained on synthetic acoustic mixtures generalize to independently recorded human signals and noise under controlled obstruction and noise conditions, and how do model families compare?

## Visual Abstract
_TODO: add `visuals/visual_abstract.png`_

## Datasets Used or Collected
| Source | Content | Use | License |
|---|---|---|---|
| AudioLDM2 (generated) | knocks, breathing, coughs | training / synthetic test | TODO |
| TTS, Hebrew + English (generated) | calls for help | training / synthetic test | TODO |
| Stable Audio Open (generated) | backup generator | training / synthetic test | TODO |
| ESC-50 | background noise | mixing | TODO |
| FSD50K | background noise | mixing | TODO |
| Freesound | background noise | mixing | TODO |
| Own recordings | controlled real test (~200 clips) | test only | own |

## Data Augmentation and Generation Methods
1. **Attributes:** predefined class-balanced grid (class, material, depth proxy, noise type, SNR)
2. **Generate:** source sounds with AudioLDM2 / TTS
3. **Obstruct:** low-pass + reverb as an approximation of sound through rubble
4. **Mix + QC:** add site noise at a set SNR (+10 to −15 dB); stratified listening check
5. **Split:** by source recording, so all derived versions stay in one split

_TODO: generation parameters, number of clips per class_

## Input/Output Examples
| Input | Obstruction | SNR | Background | Expected label |
|---|---|---|---|---|
| Knocking | concrete proxy | −5 dB | machinery | positive / knocking |

_TODO: add audio examples and spectrograms_

## Models and Pipelines Used
| Model | Role | Training |
|---|---|---|
| CNN on log-mel spectrogram | supervised baseline (required) | from scratch |
| AST / BEATs | main comparison | frozen backbone vs. full fine-tuning |
| CLAP | supplementary | zero-shot |

## Training Process and Parameters
_TODO: optimizer, learning rate, epochs, batch size, augmentation_

## Metrics
- **Synthetic test:** Macro-F1, recall on signs of life (vs. CNN baseline)
- **Controlled real test:** miss rate and false-alarm rate at a validation-chosen threshold
- **Robustness:** performance vs. SNR, obstruction level and unseen noise types
- **Data quality:** FAD (Fréchet Audio Distance), complementary

## Results
_TODO_

## Repository Structure
```
RubbleEar/
├── slides/        # proposal, interim and final presentations (PPT + PDF)
├── code/          # Python scripts and notebooks
├── data/
│   ├── generated/ # synthetic clips + metadata (CSV/JSON)
│   ├── noise/     # background noise sources
│   └── real_test/ # controlled real recordings
├── results/       # experiment results (CSV/JSON)
├── visuals/       # figures and visual abstract
├── requirements.txt
└── README.md
```

## Team Members
- Hila Paz Cagnart
- Maor Sabatani
- Avshalom Habany
