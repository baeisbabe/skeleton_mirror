# Skeleton-Based Fitness Movement Quality Assessment Using Deep Learning

**Fitness Mirror** compares a trainee's exercise with a coach's demonstration in real time using only an ordinary RGB camera. After every repetition it shows a grade (Good / Fair / Needs work) and concrete movement advice.

Undergraduate capstone project, Department of Computer Science and Information Engineering, National University of Tainan (2026). Awarded first place at the department's project exhibition.

## Pipeline

```
Coach demo video ─┐
                  ├─ MediaPipe pose (33 landmarks → NTU 25 joints)
Trainee camera ───┘
      │
      ├─ Repetition segmentation: annotated boundaries for the coach; online hysteresis
      │  segmentation for the trainee (PCA motion signal, thresholds 0.55 / 0.35)
      ├─ Each repetition resampled to 128 frames, split into five 64-frame phase windows,
      │  body-scale normalization (body_scale_v2)
      │
      ├─ Model branch: frozen CTR-GCN (SkeletonGCL pretraining) + Temporal 4-bin Readout
      │                + Directional Pairwise Head, compared phase by phase with up to five
      │                coach repetitions → raw score → grade from per-exercise percentiles
      └─ Rule branch:  range vs. coach, range vs. self, posture vs. self, trunk lean
                       → movement advice
```

- The grade comes from the model score only; the skeleton rules only produce advice.
- Training labels: geometric distance (position, bone direction, joint angle, velocity) between Fit3D Vicon 3D skeletons and the training-set medoid repetition, q = e^(−D); the model regresses √q.
- Training: 8-fold leave-one-subject-out, frozen encoder, only the Readout and Head are trained, single-stage SmoothL1 (β = 0.02), checkpoint selected by validation-subject MAE with early stopping.

## About the deployed model

- The real-time system uses the model from **fold 0** of the 8-fold LOSO (test subject s03).
- The 8-fold cross-validation was used only to **choose the training recipe and estimate generalization**. Its results are **not applied to the deployed model**: there is no model averaging or ensembling, and the model has **not been retrained on all eight subjects**.
- Model checkpoints, datasets and experiment results are not included in this repository.

## Repository layout

| Path | Contents |
|---|---|
| `main.py` | Real-time application entry point (Tkinter UI, camera or video input) |
| `app/` | UI, runtime loop, coach template management |
| `inference/` | Repetition segmentation and scoring, skeleton rules, grade conversion (`score_reference.json` holds the per-exercise score percentiles) |
| `model/` | Pairwise model, readout, heads, losses, CTR-GCN construction and adapter |
| `preprocessing/` | MediaPipe conversion, normalization, Fit3D processing, proxy labels, medoids, LOSO folds |
| `training/` | 8-fold LOSO training and feature cache |
| `evaluation/` | Metrics used during training, score-percentile reference builder |
| `configs/` | Fit3D preprocessing configuration |

## Not included (obtain separately)

| Item | How to obtain |
|---|---|
| CTR-GCN network and NTU skeleton graph | Third-party code, not redistributed. Clone [SkeletonGCL](https://github.com/OliverHxh/SkeletonGCL) (based on [CTR-GCN](https://github.com/Uason-Chen/CTR-GCN)) into `external/SkeletonGCL`, or set the `SKELETONGCL_ROOT` environment variable. `model/ctrgcn_features.py` loads its `model/ctrgcn.py` and `graph/` and adds the feature-map output needed for scoring. Please follow its license (CC BY-NC 4.0). |
| SkeletonGCL NTU-60 pretrained weights | Train or obtain them following the SkeletonGCL instructions; place them in `checkpoints/` (file names in `model/backbone.py`). |
| Fit3D dataset | Request access from the Fit3D authors; raw data goes in `train/<subject>/`. |
| NTU RGB+D 60 | Request access from NTU ROSE Lab (used only for encoder pretraining). |
| MediaPipe Pose model | Downloaded automatically when `--pose-model` is not given. |
| Scoring checkpoint, coach templates | Train and build them with the steps below. |

## Installation

```bash
python -m pip install -r requirements.txt                 # real-time system (Python 3.10 recommended)
python -m pip install -r requirements-fit3d-pairwise.txt  # preprocessing and training
```

## Usage

**1. Prepare the Fit3D pair data** (MediaPipe skeleton windows and Vicon windows)

```bash
python -m preprocessing.prepare_fit3d_pairwise --root . --artifacts-root data/processed/fit3d_pairwise_full_all4_v1 --config configs/fit3d_pairwise_full_all4.json --all-subjects
```

**2. 8-fold LOSO training** (each fold rebuilds label scales and medoids from its six training subjects)

```bash
python -m training.loso --source-root data/processed/fit3d_pairwise_full_all4_v1/subjects --output-root results/fit3d/loso/<run_name> --conditions body_scale_v2 --feature-cache
```

**3. Build coach templates and the grade reference**

```bash
python -m preprocessing.rebuild_templates --templates-dir templates/<template_set> --pairwise-checkpoint <checkpoint>
python -m evaluation.build_score_reference --root . --output inference/score_reference.json
```

**4. Run the real-time system**

```bash
python main.py --pairwise-checkpoint <checkpoint> --templates-dir templates/<template_set>
```

Use `--help` on any command for all options. The user interface is in Traditional Chinese.

## Acknowledgements

- SkeletonGCL: Huang et al., *Graph Contrastive Learning for Skeleton-based Action Recognition*, ICLR 2023
- CTR-GCN: Chen et al., *Channel-wise Topology Refinement Graph Convolution for Skeleton-Based Action Recognition*, ICCV 2021
- Fit3D: Fieraru et al., *AIFit: Automatic 3D Human-Interpretable Feedback Models for Fitness Training*, CVPR 2021
- NTU RGB+D: Shahroudy et al., CVPR 2016
- MediaPipe: Lugaresi et al., 2019
