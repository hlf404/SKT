# Learning Through Game: Skewed Transfer of Tabular Knowledge for Stronger Image Unimodal Model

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

### Running

```bash
$ CUDA_VISIBLE_DEVICES=0 python run.py pretrain=False test=False evaluate=True test_and_eval=True datatype=imaging_and_tabular dataset={YOUR_DATASET}
```

## Acknowledgment

We thank the following repos providing helpful components/functions in our work.

- [MMCL](https://github.com/paulhager/MMCL-Tabular-Imaging)
- [CHARMS](https://github.com/RyanJJP/CHARMS)
