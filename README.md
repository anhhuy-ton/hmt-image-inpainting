# HMT: Hybrid Mamba Transformer for Image Inpainting

PyTorch code for my thesis on image inpainting: filling in the missing parts of an image. HMT builds on [CMT (Continuously Masked Transformer, ICCV 2023)](https://github.com/keunsoo-ko/CMT) and adds Mamba layers to its transformer. It is trained and evaluated on CelebA-HQ faces at 256×256.

[Web demo source](https://github.com/anhhuy-ton/thesis-web-ui)

## Examples

Left to right: masked input, original image, HMT output.

<img src="samples/hmt/examples.png" width="600" alt="Four CelebA-HQ faces, each shown masked, as the original, and as filled in by HMT">

Faces are filled in convincingly, but fine detail such as the cap logo in the last row can come out distorted. [See more examples](https://github.com/anhhuy-ton/thesis-web-ui/blob/main/src/assets/samples/00001.png).

## Results

CelebA-HQ, grouped by how much of the image is masked. Best values are in bold.

| Model | PSNR ↑<br>0.01–20% | SSIM ↑<br>0.01–20% | FID ↓<br>0.01–20% | PSNR ↑<br>20–40% | SSIM ↑<br>20–40% | FID ↓<br>20–40% | PSNR ↑<br>40–60% | SSIM ↑<br>40–60% | FID ↓<br>40–60% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepFill v1 | 34.2507 | 0.9047 | 2.2141 | 26.8796 | 0.8271 | 9.4047 | 21.4721 | 0.7492 | 15.4731 |
| DeepFill v2 | 34.4735 | 0.9533 | 1.4374 | 27.3298 | 0.8657 | 5.5498 | 22.6937 | 0.7962 | 8.8673 |
| LaMa | 35.5656 | 0.9685 | 1.4309 | 28.0348 | 0.8983 | 4.4295 | 23.9419 | 0.8003 | 8.4538 |
| BAT | 35.3520 | 0.9689 | 1.0425 | 27.4249 | 0.8960 | 3.7202 | 22.3514 | 0.7962 | 7.4211 |
| MAT | 35.5466 | 0.9689 | 1.2428 | 27.6684 | 0.8957 | 3.4677 | 23.3371 | 0.7964 | **5.7284** |
| CMT (baseline) | 36.1612 | 0.9699 | **0.9457** | 28.4518 | 0.9003 | **2.8715** | 23.6818 | 0.7995 | 5.7698 |
| **HMT (this repo)** | **36.17** | **0.9704** | 1.07 | **28.66** | **0.9035** | 3.76 | **24.18** | **0.8107** | 9.41 |

HMT has the best PSNR and SSIM at every mask ratio. Its FID is worse than CMT's, most clearly on large masks.

## How it works

The model (`network/network_pro.py`) has two stages:

1. **Coarse:** 15 blocks over overlapping 16×16 patches. Each block applies CMT's masked attention and then a MambaVision mixer, each followed by a feed-forward layer. The last block uses attention only.
2. **Refine:** a Swin-based encoder-decoder with skip connections that takes the coarse outputs and the mask.

Known pixels are copied from the input, so only the masked area is generated.

Training combines an L1 reconstruction loss, a VGG19 perceptual loss and a hinge GAN loss with a spectrally normalized discriminator.

## Setup

You need Python and an NVIDIA GPU with CUDA. Training stops without CUDA, and `mamba-ssm` needs it too.

```bash
git clone https://github.com/anhhuy-ton/hmt-image-inpainting.git
cd hmt-image-inpainting
```

Install [PyTorch and torchvision](https://pytorch.org/get-started/locally/) for your CUDA version, then:

```bash
pip install mamba-ssm timm einops opencv-python pillow numpy matplotlib
```

The evaluation scripts also need:

```bash
pip install pyspng scipy scikit-learn
pip install https://github.com/podgorskiy/dnnlib/releases/download/0.0.1/dnnlib-0.0.1-py3-none-any.whl
```

Package versions aren't pinned, and trained weights aren't included in this repository.

## Data

Images and masks go in two separate folders. They are paired by sorted filename, so there must be at least as many masks as images. Images must be 256×256.

In a mask, **white marks the area to fill** and black marks the area to keep.

`gen_mask/gen_mask_256.py` creates random masks, but with the opposite colors (black marks the holes), so invert them if you want white holes:

```bash
mkdir -p masks
python gen_mask/gen_mask_256.py --dest ./masks --n 30000
```

## Training

```bash
python train.py \
  --img_dir <images> \
  --mask_dir <masks> \
  --repo_path <output folder> \
  --batch_size 8 \
  --num_workers 4
```

To resume, add both `--model_checkpoint <path>` and `--disc_checkpoint <path>`.

Losses, sample images and checkpoints are written to the output folder. By default a run stops after 48 hours and **saves checkpoints only after the first 24 hours**, at most once an hour. For shorter runs, change `duration` in `TrainSession` and the 24-hour check in `perform_logging` (`train_session.py`).

## Inference

For evaluation, `gen.py` expects the mask folder to contain `0_2`, `2_4` and `4_6` subfolders, one per mask ratio range:

```bash
python gen.py --ckpt <model.pth> --img <images> --mask <masks> --output <results> --batch_size 1
```

To process one image, put the image and its mask in their own folders. The result is saved as `00000.png`:

```bash
mkdir -p <results>
python gen_single.py --ckpt <model.pth> --img <image folder> --mask <mask folder> --output <results>
```

## Evaluation

Set `folder1` (results) and `folder2` (ground truth) at the bottom of each script, then run:

```bash
python evaluation/cal_ssim_pnsr.py
python evaluation/cal_fid.py
```

## Acknowledgements

- [CMT](https://github.com/keunsoo-ko/CMT) by Keunsoo Ko and Chang-Su Kim, the baseline this work extends
- [MambaVision](https://github.com/NVlabs/MambaVision) by NVIDIA, for the mixer design
