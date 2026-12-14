This is the official code for the paper "Learning Through Game: Skewed Transfer of Tabular Knowledge for Stronger Image Unimodal Model".

### Running

```bash
$ CUDA_VISIBLE_DEVICES=0 python run.py pretrain=False test=False evaluate=True test_and_eval=True datatype=imaging_and_tabular dataset={YOUR_DATASET}
```

## Acknowledgment

We thank the following repos providing helpful components/functions in our work.

- [MMCL](https://github.com/paulhager/MMCL-Tabular-Imaging)
- [CHARMS](https://github.com/RyanJJP/CHARMS)
