# Solar Panel Fault Detection: Agentic Federated Learning Pipeline

A modular, "agent-based" pipeline that trains and compares **10 deep-learning architectures** for **solar panel fault classification** using **federated learning** (FedAvg and FedProx), and then evaluates, ranks (TOPSIS), validates and explains (Grad-CAM) the resulting models.

Everything lives in a single notebook: `solar_pannel_agetic_pipeline.ipynb`.

> **MS Artificial Intelligence Thesis, University of Management and Technology (UMT), Lahore.**
> Author: **Shaheer Hassan** | Supervisor: *[Supervisor Name]* | Year: 2026

This repository contains the full experimental code for my MS thesis on federated, explainable solar panel fault detection.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Key Features](#2-key-features)
3. [Dataset](#3-dataset)
4. [Pipeline Architecture (the 14 agents)](#4-pipeline-architecture-the-14-agents)
5. [Models Compared](#5-models-compared)
6. [Federated Learning Setup](#6-federated-learning-setup)
7. [Installation](#7-installation)
8. [Configuration](#8-configuration)
9. [How to Run](#9-how-to-run)
10. [Outputs and Directory Layout](#10-outputs-and-directory-layout)
11. [Results](#11-results)
12. [Using Trained Models (Inference and Grad-CAM)](#12-using-trained-models-inference-and-grad-cam)
13. [Notebook Walkthrough](#13-notebook-walkthrough)
14. [Known Limitations and Notes](#14-known-limitations-and-notes)
15. [Suggested Improvements](#15-suggested-improvements)
16. [Troubleshooting](#16-troubleshooting)

---

## 1. Overview

Solar panels lose efficiency from soiling, snow, bird droppings, and physical or electrical damage. Manual inspection does not scale, and centralising inspection images from many sites raises privacy and bandwidth concerns.

This project simulates a **federated setting with 10 clients**. Each client trains locally on its own shard of images, and only model weights are shared and aggregated. The notebook:

- trains **10 CNN/Transformer architectures x 2 federated algorithms = 20 global models**,
- saves a checkpoint for each,
- evaluates them with accuracy, precision, recall, F1, confusion matrices and ROC/AUC,
- ranks them with **TOPSIS** (multi-criteria decision making),
- audits dataset and image quality,
- localises faults with **Grad-CAM**,
- and produces publication-ready visualizations and comparison tables.

## 2. Key Features

- **Federated training** with two algorithms: **FedAvg** and **FedProx** (proximal coefficient `mu = 0.01`).
- **10 backbones** from `torchvision` and `timm`, all ImageNet-pretrained with the classifier head replaced.
- **Checkpoint-aware training loop**: if a `.pth` file already exists, training is skipped and the model is loaded and evaluated instead.
- **TOPSIS** used both for model ranking and for a client-selection agent.
- **Dataset validation**: corrupted files, MD5 duplicate detection, class balance.
- **Image quality analysis**: contrast and brightness scoring with Bad / Good / Excellent labels.
- **Explainability**: Grad-CAM with an automatic target-layer picker for every supported architecture.
- **Error analysis**: per-class misclassification breakdown.
- **Comparative analysis**: master tables, bar charts, heatmaps, ranking charts, parameter counts.

## 3. Dataset

An image-folder dataset in standard `torchvision.datasets.ImageFolder` layout:

```
Solar panel Image/
├── train/
│   ├── Bird-drop/
│   ├── Clean/
│   ├── Dusty/
│   ├── Electrical-damage/
│   ├── Physical-damage/
│   └── Snow-Covered/
└── test/
    ├── Bird-drop/
    ├── Clean/
    ├── Dusty/
    ├── Electrical-damage/
    ├── Physical-damage/
    └── Snow-Covered/
```

**6 classes** (detected automatically at runtime):

| # | Class | Description |
|---|-------|-------------|
| 0 | Bird-drop | Panels soiled by bird droppings |
| 1 | Clean | Healthy, clean panels |
| 2 | Dusty | Dust or dirt accumulation |
| 3 | Electrical-damage | Electrical faults/burn marks |
| 4 | Physical-damage | Cracks and physical breakage |
| 5 | Snow-Covered | Snow on the panel surface |

**Preprocessing** (applied to every image):

- Resize to `224 x 224`
- Convert to tensor
- Normalize with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)

> The dataset itself is **not** included in this repository. Point `TRAIN_DIR` / `TEST_DIR` at your own copy.

## 4. Pipeline Architecture (the 14 agents)

The notebook organises functionality into small, single-purpose "agents" (classes or functions):

| # | Agent | Responsibility |
|---|-------|----------------|
| 1 | **`ModelAgent`** | Builds any of the 10 supported models and swaps in a `num_classes`-way head. |
| 2 | **`ClientSelector`** | TOPSIS-based client selection: scores clients on multiple criteria and keeps those at or above the median TOPSIS score. |
| 3 | **`FedAvgAgent`** | Dataset-size-weighted averaging of client weights. |
| 4 | **`FedProxAgent`** | Same aggregation as FedAvg; the difference is the proximal term during local training. |
| - | **`local_train_fedavg` / `local_train_fedprox`** | Local training routines (Adam, cross-entropy; FedProx adds `(mu/2) * ‖w - w_global‖²`). |
| 5 | **`EvalAgent`** | Per-round evaluation, CSV logging, accuracy plots, FedAvg-vs-FedProx comparison charts, final summary text. |
| 6 | **`ReportAgent`** | Console round reports. |
| 7 | **`EvalSavedModelAgent`** | Loads saved checkpoints; computes accuracy, confusion matrix, per-class precision/recall/F1/support, and ROC curves. |
| 8 | **`EvalImageQualityAgent`** | Contrast/brightness metrics, quality labels, CSV, heatmap, histogram. |
| 9 | **`DatasetValidationAgent`** | Corruption check, MD5 duplicate check, class distribution. |
| 10 | **`predict_single_image`** | Single-image inference with softmax confidence. |
| 11 | **`GradCAMAgent`** | Grad-CAM heatmaps for fault localisation. |
| 12 | **`ErrorAnalysisAgent`** | Which class gets misclassified as which. |
| 13 | **`quality_weighted_loss`** | Cross-entropy weighted by an image-quality score (defined as a utility; see notes). |
| 14 | **`SolarPanelInspectionPipeline`** | Orchestrator tying validation, quality analysis, evaluation, Grad-CAM and prediction together. |

Also included: a **TOPSIS ranking block** (all models x algorithms) and a **`ComparativeAnalysis`** block that builds master and best-per-model tables, charts and parameter counts.

## 5. Models Compared

| Source | Model identifier | Params |
|--------|------------------|--------|
| torchvision | `mobilenet_v2` | 2.23 M |
| torchvision | `resnet50` | 23.52 M |
| torchvision | `efficientnet_b0` | 4.02 M |
| torchvision | `densenet121` | 6.96 M |
| torchvision | `vgg16` | 134.29 M |
| timm | `xception41.tf_in1k` | 24.93 M |
| timm | `maxvit_tiny_tf_224.in1k` | 30.41 M |
| timm | `deit3_small_patch16_224.fb_in1k` | 21.68 M |
| timm | `convnextv2_tiny.fcmae_ft_in22k_in1k` | 27.87 M |
| timm | `swinv2_tiny_window8_224.ms_in1k` | not reported (see [limitations](#14-known-limitations-and-notes)) |

Parameter counts are for the 6-class versions, taken from the notebook's output.

## 6. Federated Learning Setup

| Hyperparameter | Value |
|----------------|-------|
| Clients | 10 |
| Communication rounds | 50 |
| Local epochs per round | 10 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | `1e-4` |
| FedProx `mu` | `0.01` |
| Device | `cpu` (configurable) |
| Algorithms | `fedavg`, `fedprox` |

**One round of training:**

1. Each client receives a copy of the current global model.
2. Each client trains locally for 10 epochs (FedAvg: plain cross-entropy; FedProx: cross-entropy plus the proximal penalty toward the global weights).
3. The server aggregates client weights with a dataset-size-weighted average.
4. The global model is evaluated on every client's train and test loader, and the averages are logged.

**FedProx local objective:**

```
L_i(w) = CE(w) + (mu / 2) * Σ_k ‖w_k − w_global,k‖²
```

**Data partitioning:** the training and test sets are each split into 10 equal-sized client shards via `torch.utils.data.random_split`. The last client receives any remainder.

## 7. Installation

Python 3.10+ is recommended (the notebook was run on Python 3.12).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install torch torchvision timm numpy pandas matplotlib seaborn scikit-learn pillow
pip install opencv-python-headless   # needed for the Grad-CAM gallery visualization
pip install jupyter
```

For GPU training, install the CUDA build of PyTorch from <https://pytorch.org/get-started/locally/>.

Pretrained weights are downloaded automatically on first use (`torchvision` and `timm`), so the first run needs internet access.

## 8. Configuration

Edit the **CONFIGURATION** cell near the top of the notebook:

```python
TRAIN_DIR = r"path/to/Solar panel Image/train"
TEST_DIR  = r"path/to/Solar panel Image/test"
SAVE_DIR  = "saved_models"

NUM_CLIENTS  = 10
ROUNDS       = 50
LOCAL_EPOCHS = 10
BATCH_SIZE   = 32
LR           = 0.0001
MU           = 0.01          # FedProx proximal coefficient
DEVICE       = "cpu"         # set to "cuda" if a GPU is available

MODELS     = [...]           # the 10 architectures listed above
ALGORITHMS = ["fedavg", "fedprox"]
```

Also update the hard-coded Windows path in `EvalSavedModelAgent.results_dir` (the notebook currently points to a local `D:\...\results_eval` folder).

## 9. How to Run

1. Launch Jupyter and open `solar_pannel_agetic_pipeline.ipynb`.
2. Set `TRAIN_DIR`, `TEST_DIR` and `DEVICE` in the configuration cell.
3. **Run all cells in order** (the later cells depend on earlier ones).

```bash
jupyter notebook solar_pannel_agetic_pipeline.ipynb
```

> **Runtime warning:** the full run is 20 model/algorithm combinations x 50 rounds x 10 clients x 10 local epochs. On CPU this is extremely slow. Use a GPU, or reduce `ROUNDS`, `LOCAL_EPOCHS` and the `MODELS` list for a quick test (for example `MODELS = ["mobilenet_v2"]`, `ROUNDS = 3`, `LOCAL_EPOCHS = 1`).

**Resuming:** if `saved_models/<model>_<algo>_federated_final.pth` exists, the training loop skips that combination, evaluates the checkpoint, and registers a single-round history so downstream cells still work. Delete a checkpoint to retrain it.

**Running only evaluation/visualization:** if you already have checkpoints, run the setup, data-loading and agent-definition cells, then jump to the evaluation, TOPSIS, visualization and comparison cells.

**Orchestrator usage:**

```python
pipeline = SolarPanelInspectionPipeline(
    train_dataset=full_train,
    test_loader=test_loader,
    class_names=class_names,
    saved_models=saved_models,
    device=DEVICE,
)
pipeline.run_full_pipeline()                      # validation + quality + evaluation
pipeline.fault_localization_demo("resnet50_fedavg", "path/to/image.jpg")
pipeline.predict_image("path/to/image.jpg", "resnet50_fedavg")
```

## 10. Outputs and Directory Layout

```
.
├── solar_pannel_agetic_pipeline.ipynb
├── saved_models/                     # final global model checkpoints (.pth)
│   └── <model>_<algo>_federated_final.pth     (dots in model names become "_")
├── results/                          # training curves
│   ├── <model>_<algo>_accuracy.csv            # per-round train/test accuracy
│   ├── <model>_<algo>_plot.png
│   ├── <model>_fedavg_vs_fedprox.png
│   ├── model_comparison.png
│   └── final_accuracy_summary.txt
├── results_eval/                     # saved-model evaluation
│   ├── <key>_confusion_matrix.png
│   ├── <key>_classification_report.csv
│   ├── <key>_roc_curve.png
│   └── <key>_gradcam_demo.png
├── results_quality/                  # image quality audit
│   ├── image_quality.csv
│   ├── image_quality_heatmap.png
│   └── image_quality_histogram.png
├── results_topsis/                   # TOPSIS ranking
│   ├── topsis_comparison_table.csv
│   ├── topsis_ranking_scores.csv
│   └── topsis_model_ranking_bar.png
├── results_comparative/              # master comparison
│   ├── comparative_analysis_all_models.csv
│   ├── comparative_analysis_best_per_model.csv
│   ├── comparative_bar_all_models.png
│   ├── comparative_ranking_best_model.png
│   └── comparative_heatmap_all_models.png
└── results_new_viz/                  # paper-ready figures
    ├── viz1_client_class_distribution.png
    ├── viz2_client_class_heatmap.png
    ├── viz7_overlay_roc_curves.png
    ├── viz8_radar_all_models.png
    ├── viz9_topsis_heatmap_table.png
    ├── viz11_client_selection_frequency.png
    └── viz13_gradcam_gallery.png
```

## 11. Results

Final test-set results from the notebook's comparative analysis (macro-averaged precision/recall/F1):

| Model | Algorithm | Accuracy | Precision | Recall | F1 | Macro-AUC |
|-------|-----------|:--------:|:---------:|:------:|:--:|:---------:|
| MobileNetV2 | FedAvg | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 0.9996 |
| MobileNetV2 | FedProx | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 0.9997 |
| ResNet50 | FedAvg | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 0.9990 |
| ResNet50 | FedProx | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 1.0000 |
| EfficientNet-B0 | FedAvg | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 0.9999 |
| EfficientNet-B0 | FedProx | 0.9933 | 0.9935 | 0.9933 | 0.9933 | 1.0000 |
| DenseNet121 | FedAvg | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 0.9999 |
| DenseNet121 | FedProx | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 1.0000 |
| VGG16 | FedAvg | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 1.0000 |
| VGG16 | FedProx | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 1.0000 |
| Xception41 | FedAvg | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 1.0000 |
| Xception41 | FedProx | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 1.0000 |
| MaxViT-Tiny | FedAvg | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 0.9991 |
| MaxViT-Tiny | FedProx | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 0.9991 |
| DeiT3-Small | FedAvg | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 1.0000 |
| DeiT3-Small | FedProx | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 1.0000 |
| ConvNeXtV2-Tiny | FedAvg | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 1.0000 |
| ConvNeXtV2-Tiny | FedProx | 0.9967 | 0.9967 | 0.9967 | 0.9967 | 1.0000 |

**Takeaways**

- Almost every model reaches **about 99.7% test accuracy**, so differences between architectures are tiny. Only EfficientNet-B0 + FedProx is slightly lower (99.33%).
- **FedAvg and FedProx perform essentially the same** here. This is expected with randomly (IID-like) partitioned client data, where FedProx's proximal term has little to correct.
- Because results are saturated, **model size and cost become the practical deciding factor**. MobileNetV2 (2.23 M params) matches VGG16 (134.29 M params), making it the most attractive choice for edge/on-site deployment.
- TOPSIS scores are 1.0 for nearly all entries because the underlying metrics are tied. Treat the ranking as a tie, not a meaningful ordering (see notes).

## 12. Using Trained Models (Inference and Grad-CAM)

**Predict a single image**

```python
model = EvalSavedModelAgent.load_model(
    "mobilenet_v2", "saved_models/mobilenet_v2_fedavg_federated_final.pth",
    NUM_CLASSES, device=DEVICE,
)
result = predict_single_image("sample.jpg", model, class_names, device=DEVICE)
print(result["prediction"], f"{result['confidence']*100:.2f}%")
```

**Grad-CAM fault localisation**

```python
layer  = GradCAMAgent.get_target_layer(model, "mobilenet_v2")
cam_ag = GradCAMAgent(model, layer)
cam    = cam_ag.generate(img_tensor, class_idx)
GradCAMAgent.save_heatmap(img_tensor, cam, "gradcam.png")
```

The `get_target_layer` helper supports all ten architectures (ResNet, DenseNet, EfficientNet, MobileNet, VGG, Xception, ConvNeXtV2, MaxViT, SwinV2, DeiT3).

## 13. Notebook Walkthrough

| Section | What it does |
|---------|--------------|
| Imports | PyTorch, torchvision, timm, scikit-learn, matplotlib, seaborn. |
| Configuration | Paths, FL hyperparameters, model list, transforms. |
| Load data and split into clients | `ImageFolder` loading, equal random client shards, per-client loaders, full test loader. |
| Agents 1 to 4 | Model factory, TOPSIS client selector, FedAvg, FedProx. |
| Local training | FedAvg and FedProx local loops. |
| Agents 5 and 6 | Evaluation, plotting, CSV logging, reporting. |
| Federated training loop | Trains/loads all model x algorithm combinations, saves checkpoints, builds comparison charts. |
| Agent 7 | Evaluates saved models (confusion matrix, classification report, ROC). |
| Agents 8 and 9 | Image quality and dataset validation. |
| Agents 10 to 13 | Inference, Grad-CAM, TOPSIS ranking, error analysis, quality-weighted loss. |
| Agent 14 | Orchestrator pipeline. |
| Visualization | Client class distribution, heatmaps, overlay ROC, radar charts, TOPSIS heatmap, client selection frequency, Grad-CAM gallery. |
| Comparative analysis | Master table, best algorithm per model, charts, parameter counts. |

## 14. Known Limitations and Notes

Noted while reading the notebook, so you can interpret the results correctly:

1. **SwinV2-Tiny is missing from the final comparison.** The comparative analysis reports "Comparing 9 models (skipped: swinv2_tiny_window8_224.ms_in1k)", and the evaluation output stops at its first entry. Its checkpoint was likely missing or failed to load. The 9 other models are fully compared.
2. **TOPSIS ranking block uses placeholder metrics.** In the first TOPSIS cell, Precision, Recall and F1 are hard-coded to `0.0` ("replace with real values"). The later comparative analysis uses real metrics. Use `results_comparative/` for final rankings.
3. **TOPSIS ties.** With near-identical metrics, scores saturate at 1.0 for most models, so the ranking carries little information.
4. **Client data is not truly non-IID.** Shards are created with `random_split`, so they are approximately IID. The visualization titles mention "non-IID heterogeneity", but the split does not enforce it, which is why FedProx shows no real advantage.
5. **`ClientSelector` (TOPSIS) is defined but not used in the training loop.** Every round trains on all 10 clients. The client-selection visualization (VIZ 11) is a separate analysis.
6. **Quality-weighted evaluation is effectively unweighted.** In `EvalAgent.evaluate`, the weight is `w / (w + 1e-9)`, which is approximately 1 for any non-zero contrast. `quality_weighted_loss` is defined but not used in training.
7. **Evaluation partly overlaps data.** Per-round "test accuracy" averages over client test shards (random splits of the test set), while final metrics use the full test set.
8. **Small test set / possible saturation.** Accuracy values of 0.9967 and 0.9933 correspond to one or two errors, which suggests a test set of about 300 images (inferred from the numbers). Differences between models are not statistically meaningful at this size. Consider cross-validation or a larger held-out set.
9. **"Train" accuracy** is the global model's accuracy on client training shards (evaluated in eval mode, no augmentation).
10. **ROC from logits.** ROC curves are computed from raw logits rather than softmax probabilities. AUC is unaffected by monotonic transforms per class, but probability-based calibration analysis would need softmax.
11. **Checkpoint-skip behaviour** records only a single-round history for loaded models, so per-round training curves are unavailable for resumed runs.
12. **Hard-coded Windows paths** for data and evaluation outputs must be adapted to your machine.
13. **Grad-CAM hook:** the notebook uses `register_backward_hook`, which emits a deprecation warning. `register_full_backward_hook` is preferred.
14. Training runs on **CPU** by default, and the evaluator moves the model to CPU and processes images one at a time, which is slow.

## 15. Suggested Improvements

- Create **true non-IID partitions** (for example Dirichlet label skew) to properly test FedProx against FedAvg.
- Actually **plug `ClientSelector`** into the training loop for partial client participation.
- Report TOPSIS using **real precision/recall/F1** plus efficiency criteria (parameters, latency, model size) so ranking is not a tie.
- Add **data augmentation** and a separate **validation split**; report confidence intervals or repeated runs with different seeds.
- Fix `EvalAgent.evaluate` to batch inputs and use a meaningful quality weight.
- Move configuration into a YAML/`argparse` file and refactor the notebook into a Python package with a CLI.
- Add experiment tracking (TensorBoard / Weights & Biases) and fix random seeds for reproducibility.
- Investigate and rerun **SwinV2-Tiny**.

## 16. Troubleshooting

| Problem | Fix |
|---------|-----|
| `FileNotFoundError` on the data path | Update `TRAIN_DIR` / `TEST_DIR`; check folder names match class names. |
| Training is extremely slow | Set `DEVICE = "cuda"`, lower `ROUNDS`/`LOCAL_EPOCHS`, or limit `MODELS`. |
| `ValueError: Model '...' is not supported` | The name must match one in `MODELS` (and `TIMM_MODELS` for timm models). |
| `No target layer mapping for model` | Add a mapping to `GradCAMAgent.get_target_layer`. |
| Grad-CAM gallery import error | `pip install opencv-python-headless`. |
| Checkpoint not found during evaluation | Run the training loop first, or ensure filenames use `_` in place of `.` (for example `xception41_tf_in1k_fedavg_federated_final.pth`). |
| Out-of-memory | Reduce `BATCH_SIZE`; use a smaller model. |
| Pretrained weights fail to download | Check internet access; `timm` and `torchvision` fetch weights on first use. |

---

## Citation / Acknowledgements

If you use this work, please cite the thesis:

```bibtex
@mastersthesis{hassan_solar_fl,
  author = {Hassan, Shaheer},
  title  = {[Thesis Title]},
  school = {University of Management and Technology (UMT)},
  year   = {2026},
  type   = {MS Thesis, Artificial Intelligence}
}
```

Acknowledgements: my supervisor *[Dr. Shaista Habib]* and co-supervisor *[Danial Adeeb]*, the UMT MS Artificial Intelligence programme, and the open-source libraries used: **PyTorch**, **torchvision**, **timm**, **scikit-learn**, **matplotlib**, **seaborn**.

Federated algorithms referenced:

- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg).
- Li et al., *Federated Optimization in Heterogeneous Networks* (FedProx).
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*.
- Hwang & Yoon, *Multiple Attribute Decision Making* (TOPSIS).

## License

Copyright (c) 2026 Shaheer Hassan.

The dataset is not covered by this license and remains subject to its original terms. Pretrained weights from `torchvision` and `timm` are subject to their own respective licenses.
