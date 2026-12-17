# Learning Through Game: Skewed Transfer of Tabular Knowledge to Strengthen Image Model

This is the official code for the paper "Learning Through Game: Skewed Transfer of Tabular Knowledge for Stronger Image Unimodal Model".

## ✨ Motivation

Existing cross-modal transfer overlooks modality imbalance and asymmetric modality relationship, which limits the auxiliary benefits of tabular data for image models.

## 📖 Overview

We propose SKT to address this issue by adaptive integration of modality gradients in a shared parameter space. SKT introduces a multimodal shared head and designs a two-step Nash Bargaining strategy. In the first step, SKT seeks a point of modality balance and uses preference awareness in the second step to steer combined gradients toward image-beneficial directions.

## 🚀 Quick Start

**Requirements**

* python 3.8
* pytorch 1.13.1
* torchaudio 0.13.1
* torchvision 0.14.1 
* torch-lightning 1.6.4
* pl-bolts 0.5.0
* opencv 4.9.0.80
* numpy 1.24.1

### Dataset

The DVM cars dataset is open-access and can be found [here](https://deepvisualmarketing.github.io/).

The CelebA dataset is open-access and can be found [here](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html).

The SUN dataset is open-access and can be found [here](https://groups.csail.mit.edu/vision/SUN/hierarchy.html).

The Adoption dataset is open-access and can be found [here](https://www.kaggle.com/competitions/petfinder-adoption-prediction).

The Pawpularity dataset is open-access and can be found [here](https://www.kaggle.com/competitions/petfinder-pawpularity-score).

The Avito dataset is open-access and can be found [here](https://www.kaggle.com/competitions/avito-demand-prediction).

### Training

For training, we provide hyper-parameter settings in `/configs/configs.yaml`.

Your data should be constructed in `/configs/dataset`.

### Running

```bash
$ CUDA_VISIBLE_DEVICES=0 python run.py pretrain=False test=False evaluate=True test_and_eval=True datatype=imaging_and_tabular dataset={YOUR_DATASET}
```

## 📘 Citation

If you find this work useful, consider giving this repository a star ⭐️ and citing 📑 our paper as follows:

```bibtex
@inproceedings{Huang2027skt,
  title={Learning Through Game: Skewed Transfer of Tabular Knowledge to Strengthen Image Model},
  author={Longfei Huang, Shangdong Yang and Yang Yang},
  booktitle={AAAI},
  year={2027},
}
```

## Acknowledgment

We thank the following repos providing helpful components/functions in our work.

- [MMCL](https://github.com/paulhager/MMCL-Tabular-Imaging)
- [CHARMS](https://github.com/RyanJJP/CHARMS)
