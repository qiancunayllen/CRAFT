<div align="center">

# 🧩 CRAFT: The Boundary Already Lies in Concepts

### Concept-Matrix Learning for On-the-Fly Category Discovery

<p>
  <img alt="AAAI 2027" src="https://img.shields.io/badge/AAAI-2027-1f6feb.svg">
  <a href="LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-4E94CE.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.8-3776AB.svg">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-1.10-EE4C2C.svg">
</p>

<p><strong>CRAFT replaces hash codes with structured concept activations as category identities for on-the-fly category discovery.</strong></p>

</div>

---

## ⭐ Updates

- CRAFT is accepted by AAAI 2027! 🎉
- Code and the concept-construction pipeline are released.

---

## 💪 Highlights

- We characterize two fundamental limitations of hash-based category identities: unstable intra-class signatures and weak dimension-wise discriminability.
- To our knowledge, CRAFT is the first OCD framework to unify representation learning and online discovery in an image-grounded concept space, where categories are defined by structured concept activation patterns.
- We construct an image–concept matrix to establish semantically grounded concept coordinates and use its structure to guide contrastive learning, with concept-dissimilar same-class samples as positives and concept-similar cross-class samples as negatives. At inference, class-adaptive prototype matching performs category assignment and creation directly in the same concept space.
- Experiments on eight fine-grained OCD benchmarks establish new state-of-the-art performance and validate the superior stability and discriminability of concept-based category identities.

---

## 📚 Table of Contents

- [💡 Introduction](#-introduction)
- [🔧 Installation](#-installation)
- [📁 Data Preparation](#-data-preparation)
- [🚀 Reproduction](#-reproduction)

---

## 💡 Introduction

On-the-fly category discovery (OCD) aims to recognize known categories and discover novel ones from an unlabeled data stream, using only labeled known-class data for training. Existing methods typically rely on compact hash codes as online category identities. We systematically diagnose this design through two dedicated measures, intra-class inconsistency and per-dimension discriminative information, revealing that hash codes are unstable within categories and insufficiently discriminative across dimensions. This motivates a shift toward visual concepts with explicit and compositional semantics.

<div align="center">
  <img src="assets/hash_weakness.png" width="95%" />
  <br>
  <em>Hash codes are unstable and weakly discriminative as category identities. (a) Each bar denotes a distinct 12-bit code, and its height is the number of novel classes mapped to it. (b) Intra-class flip probabilities of PHE hash bits and our concept activations; darker colors indicate more frequent flips. (c) Our concept dimensions are more informative about category identity (anMI) than PHE hash bits, across eight datasets.</em>
</div>

To this end, we propose **CRAFT** (**C**oncept-mat**R**ix le**A**rning **F**or on-**T**he-fly category discovery), which establishes a new concept-based paradigm for OCD by replacing conventional hash codes with structured concept activations as category identities. We first extract image-level visual attributes with an LVLM and canonicalize them into a shared binary image–concept matrix.

<div align="center">
  <img src="assets/concept_build.jpg" width="70%" />
  <br>
  <em>Image–concept matrix construction. We extract image-level concepts, disentangle and canonicalize them within and across classes, and assemble the retained concepts into a shared image–concept matrix.</em>
</div>

Guided by this matrix, CRAFT learns representations in two stages: it first grounds each bottleneck dimension in an explicit visual concept and then freezes the bottleneck, performing concept-guided contrastive learning with concept-dissimilar same-class samples as hard positives and concept-similar cross-class samples as hard negatives. At inference, class prototypes and adaptive similarity thresholds in the concept-activation space enable immediate category assignment and novel-category creation.

<div align="center">
  <img src="assets/pipeline.png" width="95%" />
  <br>
  <em>Overview of CRAFT. We construct an image–concept matrix from support images, use it for concept grounding and concept-guided hard-pair learning in two stages, and perform prototype-based online discovery in the learned concept space.</em>
</div>

---

## 🔧 Installation

```bash
git clone https://github.com/qiancunayllen/CRAFT.git
cd CRAFT
conda create -n craft python=3.8
conda activate craft
pip install -r requirements.txt
```

---

## 📁 Data Preparation

Download the datasets and arrange them under a single root directory `<DATA_ROOT>`:

```
<DATA_ROOT>/
├── cub/
│   └── CUB_200_2011/
│       ├── images/
│       ├── images.txt
│       ├── image_class_labels.txt
│       └── train_test_split.txt
├── stanford_cars/
│   ├── cars_train/
│   ├── cars_test/
│   └── devkit/
├── oxford_pets/
│   └── oxford-iiit-pet/
├── food101/
│   └── food-101/
└── iNaturalist/
    ├── Animalia/
    ├── Arachnida/
    ├── Fungi/
    └── Mollusca/
```

---

## 🚀 Reproduction

We release the full concept-construction pipeline with CUB as the example. The steps below build the CUB image–concept matrix from scratch and then train and evaluate CRAFT.

### 1. Configure API keys and data path

```bash
cp .env.template .env
```

Edit `.env`:

```bash
# Concept extraction (VLM)
HF_BASE_URL=https://router.huggingface.co/v1
HF_ACCESS_TOKEN=<your Hugging Face token>
HF_VLM_MODEL=Qwen/Qwen3-VL-235B-A22B-Instruct:novita

# Concept canonicalization (LLM)
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=<your OpenAI API key>
OPENAI_LLM_MODEL=gpt-5.5-2026-04-23

# Dataset root
OCD_DATA_ROOT=<DATA_ROOT>
```

### 2. Build the image–concept matrix

Run the following commands from the repository root. Every step reads the output of the previous one from `attrs_gen/out/`.

```bash
# (I) Concept extraction: one VLM call per support image
python -m attrs_gen.VLM_Generation --dataset cub

# (II-a) Disentangle compound phrases into atomic concepts
python -m attrs_gen.step0_index_atomize all --dataset cub

# (II-b) Merge equivalent concepts within each class
python -m attrs_gen.step1_intra_class all --dataset cub

# (II-c) Consolidate concepts across classes
python -m attrs_gen.step2_inter_class all --dataset cub

# (III) Assemble the binary image–concept matrix
python -m attrs_gen.build_matrix --dataset cub
```

| Step | Output |
|:--|:--|
| Concept extraction | `attrs_gen/out/vlm_raw/cub.jsonl` |
| Atomization | `attrs_gen/out/step0_atomic/cub.json` |
| Intra-class deduplication | `attrs_gen/out/step1_merged/cub.json` |
| Inter-class deduplication | `attrs_gen/out/step2_global/cub.json` |
| Image–concept matrix | `attrs_gen/out/matrix_label/cub.npy`, `cub_meta.json` |

Prompts, the CUB dataset configuration and the taxonomy file are in `attrs_gen/configs/cub.py` and `attrs_gen/taxonomy/cub.json`. For CUB, the matrix covers 1,498 support images and 776 concepts.

### 3. Train and evaluate

```bash
bash scripts/run_cub.sh
```

Training runs in two phases, and the query stream is evaluated after every epoch:

| Phase | Objective | Epochs | Checkpoints |
|:--|:--|:-:|:--|
| Concept grounding | BCE with the image–concept matrix | 50 | `exp/cub/warmup/last.pth` |
| Concept-guided contrastive learning (CBL frozen) | Hard-pair SupCon | 10 | `exp/cub/supcon/last.pth` |

Each phase keeps the checkpoint of its last epoch, and phase 2 starts from the phase-1 `last.pth`; no checkpoint is selected using the query stream. The final All / Old / New accuracy and the estimated number of categories are written to `exp/cub/supcon/cub.log`.
