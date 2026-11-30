# Cry app: initial project

A project to explore whether an infant's cry (hunger, tiredness, other causes) can be classified from the audio alone.

## Structure

- `data/cleaned/`: cleaned subset of the Donate-a-Cry corpus (457 WAV files, 8 kHz, mono), organised by label.
- `data/DONATEACRY_README.md`: original description of the corpus.
- `scripts/features.py`: extracts simple acoustic features (energy, zero-crossing rate, centroid, rolloff, spectral flatness, estimated pitch, band energies).
- `scripts/train_baseline.py`: trains basic classifiers with validation grouped by app instance (`GroupKFold`).
- `results/`: features and evaluation reports.

## How to run

```bash
python3 scripts/features.py
python3 scripts/train_baseline.py
```

Requires `numpy`, `scipy` and `scikit-learn`.

## Baseline results

Hungry vs. tired task (406 samples; 24 tired samples from 16 app instances):

| Model | Balanced accuracy | Macro-F1 |
|---|---|---|
| Majority (baseline) | 0.500 | 0.485 |
| Logistic regression | 0.493 | 0.446 |
| Random forest | 0.500 | 0.485 |

The models do not beat the baseline. They predict "hungry" for almost everything. With this data and these features, **there is not enough signal to tell hunger from tiredness**.

Multiclass task (457 samples): no model beats the baseline. The minority classes (belly pain, burping, discomfort, tired) have between 8 and 27 examples each.

## Limitations

- **Extreme imbalance.** 382 of 457 samples are hungry. Tired has only 24, from 16 different app instances.
- **Self-reported labels.** Parents assigned the labels without verification, so a "tired" label may be wrong.
- **Simple features.** The project uses spectral statistics and a rough pitch estimate. More sophisticated models (MFCCs, neural networks) may capture more, but with so few tired examples this is hard to validate.
- **No context.** Studies show that context (time since last feed, time awake) explains more than the audio does.
- **Audio format.** Files are 8 kHz, which limits the high frequencies of the cry.

## Licence and attribution

The data comes from the **Donate-a-Cry** corpus, published under the **ODbL** and **DbCL**. Corpus contact: hello@newparentsapps.com.
Any derived database must be shared under the same licence.

## Disclaimer

This is not a medical device or a diagnostic tool. If the crying is persistent, the baby has a fever or cannot be soothed, consult the pediatrician.

## Data

The raw audio (`data/cleaned/`, 457 WAV files) is not stored in this repository. Download the Donate-a-Cry corpus from https://github.com/gveres/donateacry-corpus and place the cleaned folder under `data/cleaned/` to reproduce the baseline results.

## App

Open `docs/index.html` (served by GitHub Pages) through a local server (`python3 -m http.server 8000`, then `http://localhost:8000`) so the browser allows microphone access.

## Public version (GitHub Pages)

The app is published at `https://albertpalau1.github.io/cry-app/` once GitHub Pages is enabled with source `main` / `/docs`. Entries and recordings stay in each visitor's browser; nothing is uploaded.
