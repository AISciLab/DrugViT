# DrugViT

DrugViT is a multiscale Vision Transformer framework for anticancer drug response prediction based on high-content microscopy images and transcriptomic profiles of cancer cell lines. Specifically, a relative distance-enhanced ViT module captures fine-grained phenotypic characteristics within each local image block, followed by a standard ViT module that models long-range dependencies across all blocks to learn global morphological distributions. The resulting cross-scale phenotypic representations are adaptively fused and integrated with transcriptomic profiles of cell lines to predict drug response.

![](fig-pipline.png)

## Environment

- Python ≥ 3.9  
- PyTorch ≥ 2.1  
- CUDA ≥ 11.8

## Training

Run the training script:

```python
cd model
python train.py
```

The script will automatically perform dataset splitting, model training, validation, and testing.

## Output

Training outputs are saved to the directory specified in `drugvit_cfg.py`.

The output directory contains:

```
Model_save/        # model checkpoints
runs/              # TensorBoard logs
log.txt            # training and evaluation logs
best_model.pth     # best model parameters
```