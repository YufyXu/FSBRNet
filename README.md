# FSBRNet: Frequency-Spatial Basis Retrieval with Closed-Loop Self-Calibration for All-in-One Blind Image Restoration

Official PyTorch implementation of **FSBRNet**, a lightweight all-in-one blind image restoration network that calibrates degradation priors through two queries within a single forward pass—without test-time task labels or text prompts.

<p align="center">
  <img src="assets/architecture.png" width="96%" alt="FSBRNet Architecture">
</p>

## Highlights

- **Single-Forward-Pass Closed-Loop Prior Calibration (RBSC):** Reuses a shared dictionary bank twice within one forward pass by predicting an intermediate coarse restoration and its RMS-normalized residual to refine the initial degradation prior before decoding, regularized during training via label-free target-conditioned residual distillation.
- **Frequency-Spatial Orthogonal Degradation Bank (FS-ODB):** Splits bottleneck queries via a parameter-free 2D Haar discrete wavelet transform into separate low- and high-frequency orthogonality-regularized dictionaries for continuous prior retrieval without discrete task buckets.
- **Spatially-Adaptive Low-Rank Modulation (SALR-Mod):** Propagates the calibrated prior across all four multiscale decoder stages via pixel-wise spatial gating and rank-8 channel mixing.
- **Lightweight & Blind:** Uses a single unified architecture (**19.82M** parameters, **21.79 GMACs** at $256\times 256$) across both 3-degradation and 5-degradation benchmarks with zero task labels or text prompts at inference.

## Release Plan

- [x] Release model architecture, training, and evaluation code (`3D` & `5D` benchmarks)
- [ ] Release pretrained checkpoints (`FSBRNet-3D` and `FSBRNet-5D`) upon paper acceptance

## Main Results

### Three-Degradation Blind Benchmark (3D)

PSNR (dB, $\uparrow$) / SSIM ($\uparrow$) without test-time task labels or text prompts:

| Method | CBSD68 ($\sigma=15$) | CBSD68 ($\sigma=25$) | CBSD68 ($\sigma=50$) | Rain100L | SOTS-Outdoor | Average | Params (M) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AirNet (CVPR'22) | 33.92 / 0.932 | 31.26 / 0.888 | 28.00 / 0.797 | 34.90 / 0.967 | 27.94 / 0.962 | 31.20 / 0.909 | 8.93 |
| IDR (CVPR'23) | 33.89 / 0.931 | 31.32 / 0.884 | 28.04 / 0.798 | 36.03 / 0.971 | 29.87 / 0.970 | 31.83 / 0.911 | 15.34 |
| PromptIR (NeurIPS'23) | 33.98 / 0.933 | 31.31 / 0.888 | 28.06 / 0.799 | 36.37 / 0.972 | 30.58 / 0.974 | 32.06 / 0.913 | 35.59 |
| UP-Restorer (AAAI'25) | 33.99 / 0.933 | 31.33 / 0.888 | 28.07 / 0.799 | 36.74 / 0.978 | 30.68 / 0.977 | 32.16 / 0.915 | 28.00 |
| Perceive-IR (TIP'26) | 34.13 / 0.934 | 31.53 / 0.890 | 28.31 / 0.804 | 38.29 / 0.980 | 30.87 / 0.975 | 32.63 / 0.917 | 42.02 |
| **FSBRNet (Ours)** | **34.06 / 0.935** | **31.40 / 0.892** | **28.16 / 0.804** | **37.79 / 0.979** | **31.89 / 0.979** | **32.66 / 0.918** | **19.82** |

### Five-Degradation All-in-One Benchmark (5D)

PSNR (dB, $\uparrow$) / SSIM ($\uparrow$):

| Method | CBSD68 ($\sigma=25$) | Rain100L | SOTS-Outdoor | GoPro | LOL-v1 | Average | Params (M) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AirNet (CVPR'22) | 30.91 / 0.882 | 32.98 / 0.951 | 21.04 / 0.884 | 24.35 / 0.781 | 18.18 / 0.735 | 25.49 / 0.847 | 8.93 |
| PromptIR (NeurIPS'23) | 31.20 / 0.885 | 36.17 / 0.970 | 30.41 / 0.972 | 28.71 / 0.851 | 22.08 / 0.829 | 29.71 / 0.901 | 35.59 |
| DCPT-Restormer (ICLR'25) | 31.46 / 0.888 | 36.68 / 0.975 | 29.86 / 0.973 | 28.95 / 0.879 | 23.26 / 0.842 | 30.04 / 0.911 | 26.13 |
| DPPD (TIP'25) | 31.33 / 0.885 | 37.32 / 0.980 | 30.31 / 0.980 | 28.74 / 0.875 | 22.73 / 0.846 | 30.09 / 0.913 | 35.59 |
| DA-RCOT (TPAMI'25) | 31.23 / 0.888 | 37.87 / 0.980 | 30.96 / 0.975 | 28.68 / 0.872 | 23.25 / 0.836 | 30.40 / 0.910 | 40.90 |
| **FSBRNet (Ours)** | **31.25 / 0.888** | **37.63 / 0.977** | **31.44 / 0.978** | **30.09 / 0.897** | **23.40 / 0.854** | **30.76 / 0.919** | **19.82** |

## Installation

```bash
conda create -n fsbrnet python=3.10 -y
conda activate fsbrnet
pip install -r requirements.txt
```

## Dataset Preparation

Organize the training and evaluation datasets under `./data` (or pass a custom path via `--data_root`):

```text
data/
├── Train/
│   ├── Denoise/              # BSD400 + Waterloo Exploration Database (WED)
│   ├── Derain/               # Rain100L (rainy/ & gt/)
│   ├── Dehaze/               # RESIDE-OTS (synthetic/ & original/)
│   ├── Deblur/               # GoPro (blur/ & sharp/)
│   └── Lowlight/             # LOL-v1 (low/ & high/)
└── Test/
    ├── Denoise/
    │   ├── bsd68/
    │   └── urban100/
    ├── Derain/Rain100L/
    ├── Dehaze/SOTS/outdoor/
    ├── Deblur/GoPro/
    └── Lowlight/LOL-v1/
```

The standard split lists used for training are provided in [`data_dir/`](data_dir/).

## Training

FSBRNet adopts a two-stage progressive training schedule (Stage 1 on $128\times 128$ patches, followed by Stage 2 fine-tuning on $256\times 256$ patches):

### 3-Degradation Setting (3D)

```bash
bash scripts/train_3d.sh
```

### 5-Degradation Setting (5D)

```bash
bash scripts/train_5d.sh
```

### Ablation Flags

Architectural ablations reported in the paper can be run directly via CLI flags:
- `--no_fsodb`: replace FS-ODB with a single spatial orthogonal bank
- `--no_rbsc`: disable Pass-2 closed-loop self-calibration (first query only)
- `--no_salr`: disable multi-scale SALR-Mod (bottleneck conditioning only)
- `--w_ortho 0 --w_distill 0`: disable auxiliary orthogonality and distillation losses

## Evaluation & Blind Inference

### Benchmark Evaluation

```bash
# 3D benchmark (CBSD68, Urban100, Rain100L, SOTS-Outdoor, plus unseen sigma=75)
python eval.py --ckpt checkpoints/fsbrnet_3d_stage2/last.ckpt --mode 3D --data_root ./data

# 5D benchmark (adds GoPro with 256x256 Hann-windowed tiling and LOL-v1)
python eval.py --ckpt checkpoints/fsbrnet_5d_stage2_polish/last.ckpt --mode 5D --data_root ./data --gopro_tile 256 --gopro_overlap 64
```

### Standalone Blind Restoration on Custom Images

```bash
python eval.py --ckpt path/to/checkpoint.ckpt --input_dir path/to/degraded_images --output_dir ./results
```

## Project Structure

```text
FSBRNet/
├── models/
│   └── fsbrnet.py          # Self-contained FSBRNet (FS-ODB, RBSC, SALR-Mod, NAFBlock)
├── utils/
│   ├── dataset_utils.py    # 3D/5D training & benchmark evaluation datasets
│   ├── degradation_utils.py
│   └── image_utils.py
├── data_dir/               # Training split file lists
├── scripts/                # Training and evaluation shell scripts
├── train.py                # Unified 3D/5D training entry point
└── eval.py                 # Unified benchmark evaluation & blind inference
```

## Acknowledgments

Parts of our backbone and data utilities are adapted from [NAFNet](https://github.com/megvii-research/NAFNet) and [PromptIR](https://github.com/va1shn9v/PromptIR). We thank the authors for making their code publicly available.

## License

This project is released under the [MIT License](LICENSE).
