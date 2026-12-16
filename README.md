# EvoSERA

Game-inspired dynamic multi-region segmentation for medical visual question answering

This research release includes the segmentation model, regional correction controls, prompt refinement, aggregate study data and statistical checks. The CT comparison tests how information from neighboring regions affects segmentation. The question-answering experiments used their own masks.

## Reproduce the main aggregates

Run `python reproduce.py` with Python 3.10 or later. This check needs only the standard library and the six files in `data/`. It checks the 56 holdout effect estimates, reports CT gains and matched-tool answer transitions, and reconstructs the 25 pairs of means and sample standard deviations in Figure 2a. It requires no images, network or model weights.

## Data dictionary

| File | Unit and contents |
| --- | --- |
| answers.csv | Numbers of correct answers on 1,175 questions and in categories A through E (modality, presence, quantity, overlap, abstention). Only the full model received measurements in this initial comparison. |
| transitions.csv | Counts by dataset for 248 measurable questions with identical tools. Columns group correct answers in both arms, errors corrected, answers lost, and errors in both arms. |
| area.csv | Image count and sums of absolute area errors, in pixels, before confidence screening in Kvasir-SEG. |
| ct.csv | Scan counts, wins and mean Dice by CT cohort and split on reference-positive targets. Each scan is averaged over seeds before comparing arms. |
| dice_seeds.csv | Mean validation Dice for each method, dataset and seed (26, 43, 82). The plotting statistic is 100 times the within-seed difference from Static-S1. |
| holdout_effects.csv | Cohort or pooled effect estimates, including alternative controls. Each row contains the metric, sample size, model and control means, difference and 95% bootstrap limits. |

The original image collections have separate access terms. Obtain the source data from the providers listed in Supplementary Table S1. This release excludes clinical images, trained weights and individual study records. To repeat the paired analyses, extract Supplementary File 2 in a separate directory. Run its `check_transitions.py`, `check_contrasts.py` and `check_holdout.py` there. The first two require the Python standard library. The last uses NumPy. Copies of the scripts are also provided here. Run `python aggregate.py PATH_TO_EXTRACTED_SUPPLEMENT OUTPUT_DIRECTORY` to regenerate the transitions, area and CT summary files. The initial comparison and per-seed data were exported from the evaluation summary.

## Model code

- `sera_seg/five_model.py` defines the segmentation backbone, text conditioning, correction loop and losses. See `five_population_attention.py` for regional attention and action scoring, and `five_local_recheck.py` for native-grid checks.
- `regional_response.py` and `crossed_response.py` implement the four controls for the separate frozen-backbone study. In the latter module, joint mode exchanges probabilities while retaining each region's own spatial reference.
- `care_dynamic_medsam2.py` takes a separately initialized MedSAM2 predictor, an RGB image and a prompt box. It evaluates prompt changes and exports separate views.

The CPU module tests use synthetic tensors. In a project-specific environment with Python 3.12, PyTorch 2.8, dynamic-network-architectures 0.4.4, SciPy, NumPy, Pillow, nibabel and pytest, run `python -m pytest -q tests`. The text encoder additionally needs Transformers and a local BioClinicalBERT directory supplied to the constructor. Model weights, training caches, third-party backbones and VQA services must be obtained separately. These tests exercise the model components and do not rerun training or establish clinical performance.
