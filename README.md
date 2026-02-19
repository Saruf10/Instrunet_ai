🎵 InstruNetAI – Multi-Label Musical Instrument Recognition

This repository contains a script-based machine learning workflow for multi-label musical instrument recognition using CNNs trained on mel-spectrograms.

The project is built around the IRMAS dataset and supports:

audio preprocessing

CNN-based multi-label training

offline evaluation with per-class metrics

interactive inference via a Streamlit UI

This is an experimental / academic project, not a packaged library or production system.

Dataset link: https://www.kaggle.com/datasets/urvishp80/irmas-training-data

📜 Script Descriptions

preprocess.py:

Loads raw audio files

Converts audio into mel-spectrograms

Saves spectrograms as PNG images

Intended for data inspection and visualization

Not required for training, which performs feature extraction internally

Notes:

Fixed sample rate (22050 Hz)

Assumes directory names correspond to instrument labels

Uses hardcoded input/output paths

train_CNN_multilabel.py:

Loads raw audio from the IRMAS dataset

Extracts mel-spectrograms on the fly

Applies data augmentation:

time stretching

pitch shifting

additive Gaussian noise

Trains a CNN with sigmoid outputs for multi-label classification

Saves:

trained model

label-to-index mapping

training history

Model characteristics:

Fixed 2-second audio segments

Binary cross-entropy loss

Early stopping and learning-rate reduction

evaluate_multi.py:

Loads the trained model and label mapping

Runs inference on the dataset

Applies a fixed probability threshold to predictions

Generates:

per-instrument confusion matrices

multi-label precision, recall, and F1 scores

Saves confusion matrix plots to disk

This script is used for offline evaluation only.

ui_app.py:

Streamlit-based interactive interface

Upload audio files for inference

Optional comparison between two audio samples

Displays:

raw waveforms

probability-weighted waveforms

per-instrument probability bars

Exports results as a PDF report

Maintains session upload history

📊 Model Summary

Input: mel-spectrograms (128×128, 3 channels)

Architecture: CNN

Output: multi-label instrument probabilities

Loss function: binary cross-entropy

Dataset: IRMAS (training subset)

📈 Performance Notes

This is a multi-label classification problem, and model performance varies significantly across instruments.

Observed behavior:

Some instruments achieve strong precision and recall

Others show lower recall or higher false positives

These differences are primarily caused by:

class imbalance in the IRMAS dataset

overlapping timbral characteristics between instruments

fixed-length (2s) audio segmentation

threshold-based decision logic during inference

Because of this:

Overall accuracy is not a reliable metric

Evaluation focuses on per-instrument confusion matrices and multi-label precision/recall/F1 scores

Results should always be interpreted per instrument, not as a single global score.

⚠️ Known Limitations

Hardcoded dataset paths

Assumes IRMAS file-naming conventions for labels

Uneven per-class performance due to dataset imbalance

Fixed probability threshold for all instruments

No production-level optimization or error handling

Not designed for real-time inference

📌 Intended Use

Academic / coursework projects

Audio ML experimentation

Model prototyping

Portfolio demonstration

This repository is not intended for production deployment.
