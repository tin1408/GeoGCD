# GeoGCD: Geometry-Guided Hierarchical Learning for Generalized Category Discovery

This repository is the official implementation of **GeoGCD: Geometry-Guided Hierarchical Learning for Generalized Category Discovery**.

## Overview
![GeoGCD Framework](assets/Overview-architecture.png)

Generalized Category Discovery (GCD) requires learning a feature space in which both known and previously unseen categories are well organised across multiple semantic granularities. GeoGCD grounds hierarchical learning in the geometry of two complementary spaces — the feature manifold and the label simplex — through:

1. **Hybrid Soft-Label Matrix**: Fuses taxonomic similarity with a manifold-aware diffusion similarity derived from random walks on the batch graph, capturing both prior structure and the evolving cluster geometry of novel classes.
2. **Wasserstein Cross-Granularity Consistency**: Replaces the standard KL-based alignment with the 1-Wasserstein distance, which remains finite and gradient-rich even when predicted and pseudo-coarse distributions have nearly disjoint support — the typical regime for novel classes early in training.


## Requirements

To install requirements:

```bash
pip install -r requirements.txt
```

The code requires:
- Python 3.8+
- PyTorch
- DINOv2 ViT-B/14 backbone (loaded automatically via `torch.hub`)

## Datasets

We evaluate on the following benchmarks following the [Semantic Shift Benchmark (SSB)](https://github.com/sgvaze/osr_closed_set_all_you_need) protocol:

| Dataset                                                                    | Balanced | Labelled Images (`\|D_l\|`) | Known Classes (`\|Y_l\|`) | Unlabelled Images (`\|D_u\|`) | Total Classes (`\|Y_u\|`) |
| :------------------------------------------------------------------------- | :------: | :-------------------------: | :-----------------------: | :---------------------------: | :-----------------------: |
| [CUB-200-2011](http://www.vision.caltech.edu/visipedia/CUB-200-2011.html)  |    ✓     |            1.5K             |            100            |             4.5K              |            200            |
| [Stanford Cars](https://ai.stanford.edu/~jkrause/cars/car_dataset.html)    |    ✓     |            2.0K             |             98            |             6.1K              |            196            |
| [FGVC-Aircraft](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/)      |    ✓     |            1.7K             |             50            |             5.0K              |            100            |

We follow the standard GCD split: half of the classes are designated as known, and 50% of images from each known class form the labelled set. All remaining images constitute the unlabelled set.

## Training

To train GeoGCD, run the corresponding shell script for each dataset:

```bash
bash scripts/train_cub.sh
bash scripts/train_cars.sh
bash scripts/train_aircraft.sh
```

Training uses AdamW with a cosine learning rate schedule for 200 epochs.

## Evaluation

To evaluate a trained model:

```bash
bash scripts/eval.sh
```

Accuracy is reported on three splits of the unlabelled set:
- **All**: Full unlabelled set
- **Old**: Unlabelled images from known classes
- **New**: Unlabelled images from novel classes

## Results

| Variant | CUB All | CUB Old | CUB New | Cars All | Cars Old | Cars New |
| :------ | :-----: | :-----: | :-----: | :------: | :------: | :------: |
| Baseline (taxonomic + KL) | 76.70 | 78.30 | **75.90** | 77.70 | 88.70 | **72.40** |
| + Diffusion | 76.44 | 87.59 | 65.40 | 78.47 | 93.47 | 64.01 |
| + Diffusion + Wasserstein **(GeoGCD)** | **79.93** | **87.73** | 72.20 | **80.10** | **93.57** | 67.11 |

The diffusion similarity boosts Old accuracy by **+9.29** on CUB and **+4.77** on Stanford Cars. The Wasserstein consistency then recovers New accuracy by **+6.80** on CUB and **+3.10** on Stanford Cars, yielding the best overall result.


## Acknowledgements

This work builds upon [SEAL](https://github.com/Visual-AI/SEAL). We thank the authors for releasing their code.
