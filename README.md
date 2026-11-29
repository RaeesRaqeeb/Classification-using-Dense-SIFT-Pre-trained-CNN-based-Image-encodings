```markdown
# Image Classification: Dense SIFT (BoVW) vs. Pre-trained 1K/21K Encodings

This repository implements and compares two computer vision image classification pipelines on the **`pizza_steak_sushi`** dataset (`train/` and `test/` splits across 3 classes: `pizza`, `steak`, `sushi`) using a **Linear Support Vector Machine (`LinearSVC`)** classifier:

1. **Classical Computer Vision:** Multi-scale Dense SIFT descriptors quantized into Bag of Visual Words (BoVW) histograms across vocabulary sizes $K \in \{10, 50, 100, 200, 400\}$ + `LinearSVC`[cite: 3, 5].
2. **Transfer Learning:** Pooled image embeddings from 5 pre-trained ImageNet-1K / ImageNet-21K models loaded via Hugging Face + `LinearSVC`.

---

## Repository Structure

```text
├── README.md
├── requirements.txt
├── dataset/
│   ├── train/          # pizza/, steak/, sushi/
│   └── test/           # pizza/, steak/, sushi/ (75 images total: 25 pizza, 19 steak, 31 sushi)
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── dense_sift_bovw.py
│   ├── cnn_encodings.py
│   ├── eval_bovw.py
│   └── eval_cnn.py
└── scripts/
    ├── run_assignment1.py
    └── run_assignment2.py

```

---

## Methodology Comparison

| Aspect | Assignment 1: Dense SIFT + BoVW | Assignment 2: Pre-trained 1K/21K Encodings |
| --- | --- | --- |
| **Feature Paradigm** | Handcrafted local gradient descriptors

 | Deep learned hierarchical representations |
| **Input Channels** | Grayscale (`1` channel) | RGB (`3` channels, model-specific normalization) |
| **Extraction Process** | Dense grid sampling (`step=8`, scales `[4, 8, 12]`) $\rightarrow$ 128-D SIFT $\rightarrow$ MiniBatchKMeans codebook $\rightarrow$ L2-normalized word histogram

 | Frozen Hugging Face `timm` backbone (`num_classes=0`) $\rightarrow$ global pooled embedding $\rightarrow$ L2-normalization |
| **Feature Dimension** | $K \in \{10, 50, 100, 200, 400\}$ | `768` to `2048` depending on backbone |
| **Spatial & Color Info** | Discards color and global spatial layout

 | Preserves color cues, part relationships, and global context |
| **Classifier** | `StandardScaler` + `LinearSVC(C=1.0)` | `StandardScaler` + `LinearSVC(C=1.0)` |

---

## Experimental Results (Test Set — 75 Images)

### Assignment 1: Dense SIFT BoVW + Linear SVM

| Visual Words ($K$) | Test Accuracy | Macro-F1 | Pizza F1 (`n=25`) | Steak F1 (`n=19`) | Sushi F1 (`n=31`) |
| --- | --- | --- | --- | --- | --- |
| **10** | 49.33% | 0.4721 | 0.6102 | 0.3333 | 0.4727 |
| **50** | 60.00% | 0.5965 | 0.6071 | 0.5641 | 0.6182 |
| **100** | 61.33% | 0.6087 | 0.6667 | 0.5366 | 0.6230 |
| **200** | 61.33% | 0.6013 | 0.6667 | 0.5143 | 0.6230 |
| **400** | **64.00%** | **0.6399** | 0.6538 | 0.6341 | 0.6316 |

### Assignment 2: Pre-trained 1K/21K Encodings + Linear SVM

| Hugging Face Model ID | Embedding Dim | Test Accuracy | Macro-F1 | Pizza F1 (`n=25`) | Steak F1 (`n=19`) | Sushi F1 (`n=31`) |
| --- | --- | --- | --- | --- | --- | --- |
| `hf-hub:timm/densenet121.ra_in1k` | 1024 | 92.00% | 0.9205 | 0.9231 | 0.9231 | 0.9153 |
| `hf-hub:timm/resnet50.a1_in1k` | 2048 | 93.33% | 0.9303 | 0.9796 | 0.8780 | 0.9333 |
| `hf-hub:timm/efficientnet_b0.ra_in1k` | 1280 | 94.67% | 0.9435 | 0.9796 | 0.9000 | 0.9508 |
| `hf-hub:timm/convnext_small.fb_in22k_ft_in1k` | 768 | 96.00% | 0.9568 | 0.9796 | 0.9231 | 0.9677 |
| `hf-hub:timm/vit_base_patch16_224.augreg_in21k_ft_in1k` | 768 | **98.67%** | **0.9847** | 0.9796 | 0.9744 | 1.0000 |

---

## Key Takeaways

* **Vocabulary Scaling in BoVW:** Increasing visual words from `10` to `400` improves Dense SIFT accuracy from **49.33%** to **64.00%** as finer local patch textures are separated, though gains plateau between `100` and `200` words.
* **Representation Gap (+34.67% Accuracy):** Even with the exact same `LinearSVC` classifier, switching from Dense SIFT histograms (`64.00%`) to pre-trained vision representations (`92.00%–98.67%`) yields a massive jump because deep encoders preserve RGB color information, multi-scale part structure, and high-level semantic features learned from ImageNet-1K / ImageNet-21K.
* **1K vs. 21K Pre-training:** Models pre-trained on the broader **ImageNet-21K** dataset (`convnext_small` at **96.00%** and `vit_base_patch16_224` at **98.67%**, misclassifying only 1 of 75 test images) outperform ImageNet-1K-only CNN backbones (`92.00%–94.67%`).

---

## Setup & Usage

```bash
# Install dependencies
uv sync

# Run Assignment 1 (Dense SIFT BoVW + Linear SVM)
uv run python -m scripts.run_assignment1 --data-dir dataset

# Run Assignment 2 (Pre-trained 1K/21K Encodings + Linear SVM)
uv run python -m scripts.run_assignment2 --data-dir dataset

```

```

```