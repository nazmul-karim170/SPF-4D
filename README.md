<h1 align="center">PSF-4D: A Progressive Sampling Framework for View-Consistent 4D Editing</h1>

<p align="center">
  <a href="https://doi.org/10.1016/j.cag.2026.104645"><img src="https://img.shields.io/badge/Computers%20%26%20Graphics-2026-1f6feb.svg" alt="Computers & Graphics 2026"></a>
  <a href="https://arxiv.org/abs/2503.11044"><img src="https://img.shields.io/badge/arXiv-2503.11044-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License"></a>
</p>

<p align="center">
Hasan Iqbal*, Nazmul Karim*, Umar Khalid, Azib Farooq, Zichun Zhong, Chen Chen, Jing Hua<br>
<sub>* equal contribution · Wayne State University · University of Central Florida · Miami University</sub>
</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.cag.2026.104645">Paper (Computers &amp; Graphics)</a> ·
  <a href="https://arxiv.org/abs/2503.11044">arXiv</a>
</p>

> The repository name is `SPF-4D`; the method is **PSF-4D** (Progressive Sampling Framework for 4D editing).

## TL;DR

PSF-4D edits a dynamic (4D) scene from a text instruction using only the diffusion process itself, with no optical-flow or GAN helpers. A text-to-image editor is inflated into a text-to-video (T2V) editor, and the noise it starts from is controlled:

* **Auto-regressive noise model (ANM):** noise is correlated across time windows (`e_i = g e_(i-1) + sqrt(1-g^2) n_i`), which gives temporally coherent edits.
* **Cross-view noise model (CNM):** each view's noise is a shared component plus a view-specific one, which gives coherent edits across cameras.
* **View-consistent refinement (VCR):** renderings of the edited 4D model are re-noised, denoised, and blended with the rendered latents (`z = w z~ + (1-w) z`). The blend weight `w` decays over the refinement iterations.
* **View-aware positional encoding (VPE):** camera parameters are embedded and added to the time embedding.

The edited views are fused into a 4D Gaussian Splatting model. On DyNeRF, HyperNeRF and DyCheck scenes, PSF-4D outperforms Instruct-4D-to-4D and IN2N + HexPlane (tables below).

## Method

<p align="center"><img src="docs/assets/psf4d_method.svg" width="95%" alt="PSF-4D method overview"></p>

Fig. 2 of the paper has the full framework figure.

## Results (copied from the paper)

The numbers below are copied verbatim from arXiv v3 (2503.11044v3). The Computers & Graphics version is the version of record. If its tables differ, the journal version takes precedence. The commands in this README were not re-run to reproduce them.

**Table 1. Quantitative comparison across 100 dynamic scene edits.**

| Method | FVD ↓ | FID ↓ | CLIP-S ↑ | PSNR ↑ | SSIM ↑ |
|---|---|---|---|---|---|
| IN2N + HexPlane | 382.6 | 68.75 | 0.2985 | 17.28 | 0.652 |
| I4D-to-4D | 294.1 | 37.58 | 0.3045 | 19.74 | 0.697 |
| **PSF-4D (Ours)** | **215.3** | **25.39** | **0.3292** | **21.85** | **0.728** |

**Table 2. Ablation of the PSF-4D components on DyNeRF with 8 prompts.**

| Method | FVD ↓ | FID ↓ | CLIP-S ↑ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|---|
| IN2N + HexPlane | 379.2 | 64.27 | 0.2971 | 16.71 | 0.649 | 0.374 |
| I4D-to-4D | 281.5 | 34.52 | 0.3068 | 19.92 | 0.706 | 0.419 |
| PSF-4D w/o VCR | 290.4 | 39.84 | 0.2941 | 17.36 | 0.673 | 0.397 |
| PSF-4D w/o CNM | 262.8 | 33.06 | 0.2994 | 19.84 | 0.692 | 0.418 |
| PSF-4D w/o ANM | 243.7 | 28.17 | 0.3078 | 20.96 | 0.714 | 0.427 |
| PSF-4D w/o VPE | 229.1 | 26.12 | 0.3104 | 21.15 | 0.718 | 0.430 |
| **PSF-4D** | **210.4** | **22.58** | **0.3241** | **22.17** | **0.726** | 0.436 |

Hyper-parameters reported in the paper (Sec. 4.3): γ = 0.65, λ = 0.7, and ω decays from 0.9 to 0.6 during refinement. The T2V model is tuned for about 3000 iterations per scene. 4DGS uses 10k coarse and 2k fine iterations, plus 10k iterations for editing, for about 4 h on one RTX A6000.

## Code status

This repository currently contains the **4D Gaussian Splatting backbone** used by PSF-4D. That backbone is a copy of [hustvl/4DGaussians](https://github.com/hustvl/4DGaussians) at commit `843d5ac`. It includes the data preparation, training, rendering and evaluation scripts used to build and re-render the original and edited 4D scenes.

The T2V editing stage (ANM / CNM / VCR / VPE) is **not yet part of this repository**.

## Installation

These steps are the original 4DGaussians instructions, which this repository follows. They were not re-run for this README.

```bash
git clone https://github.com/nazmul-karim170/SPF-4D.git
cd SPF-4D
conda create -n Gaussians4D python=3.7
conda activate Gaussians4D
pip install -r requirements.txt
```

> **Note:** the CUDA extensions are git submodules in upstream 4DGaussians, but this repository has no `.gitmodules`. Fetch them before installing:
> ```bash
> git clone https://github.com/ingra14m/depth-diff-gaussian-rasterization submodules/depth-diff-gaussian-rasterization
> git clone https://gitlab.inria.fr/bkerbl/simple-knn.git submodules/simple-knn
> pip install -e submodules/depth-diff-gaussian-rasterization
> pip install -e submodules/simple-knn
> ```

The upstream environment used pytorch=1.13.1+cu116.

## Data

* **DyNeRF / N3DV (multi-camera):** [Neural 3D Video](https://github.com/facebookresearch/Neural_3D_Video). Extract the frames with `scripts/preprocess_dynerf.py`.
* **HyperNeRF (monocular):** [HyperNeRF dataset](https://github.com/google/hypernerf/releases/tag/v0.1), organised like [Nerfies](https://github.com/google/nerfies#datasets).
* **D-NeRF (synthetic):** [D-NeRF data](https://www.dropbox.com/s/0bf6fl0ye2vz3vr/data.zip?dl=0).

```
data/
├── dnerf/{mutant, standup, ...}
├── hypernerf/{interp, misc, virg}
└── dynerf/{cook_spinach, cut_roasted_beef, ...}/cam00/images/0000.png ...
```

## Usage (4D backbone)

```bash
# DyNeRF scene: frames -> COLMAP points -> downsample -> train
python scripts/preprocess_dynerf.py --datadir data/dynerf/cut_roasted_beef
bash colmap.sh data/dynerf/cut_roasted_beef llff
python scripts/downsample_point.py data/dynerf/cut_roasted_beef/colmap/dense/workspace/fused.ply data/dynerf/cut_roasted_beef/points3D_downsample2.ply
python train.py -s data/dynerf/cut_roasted_beef --port 6017 --expname "dynerf/cut_roasted_beef" --configs arguments/dynerf/cut_roasted_beef.py

# Quick demo on a synthetic D-NeRF scene
python train.py -s data/dnerf/bouncingballs --port 6017 --expname "dnerf/bouncingballs" --configs arguments/dnerf/bouncingballs.py

# Render and evaluate
python render.py --model_path "output/dnerf/bouncingballs/" --skip_train --configs arguments/dnerf/bouncingballs.py
python metrics.py --model_path "output/dnerf/bouncingballs/"
```

Other scripts: `export_perframe_3DGS.py` exports per-timestamp Gaussians, `merge_many_4dgs.py` merges trained models, `colmap.sh` and `scripts/downsample_point.py` build the initial point cloud, and `multipleviewprogress.sh` prepares custom multi-view captures. See [docs/viewer_usage.md](docs/viewer_usage.md) for the viewer.

## Repository structure

```
arguments/          per-dataset configs (dnerf, dynerf, hypernerf, dycheck, multipleview)
scene/              4D Gaussian model, HexPlane deformation field, dataset readers
gaussian_renderer/  differentiable rasterization wrapper
scripts/            data conversion / preprocessing / training helpers
train.py render.py metrics.py full_eval.py
docs/assets/        method diagram
```

## Citation

```bibtex
@article{iqbal2026psf4d,
  title   = {PSF-4D: A Progressive Sampling Framework for View-Consistent 4D Editing},
  author  = {Iqbal, Hasan and Karim, Nazmul and Khalid, Umar and Farooq, Azib and Zhong, Zichun and Chen, Chen and Hua, Jing},
  journal = {Computers \& Graphics},
  year    = {2026},
  doi     = {10.1016/j.cag.2026.104645}
}
```

Please also cite the 4D Gaussian Splatting backbone:

```bibtex
@InProceedings{Wu_2024_CVPR,
  author    = {Wu, Guanjun and Yi, Taoran and Fang, Jiemin and Xie, Lingxi and Zhang, Xiaopeng and Wei, Wei and Liu, Wenyu and Tian, Qi and Wang, Xinggang},
  title     = {4D Gaussian Splatting for Real-Time Dynamic Scene Rendering},
  booktitle = {CVPR},
  year      = {2024},
  pages     = {20310-20320}
}
```

## Acknowledgements

The 4D backbone is [4DGaussians](https://github.com/hustvl/4DGaussians), which builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [K-Planes](https://github.com/Giodiro/kplanes_nerfstudio), [HexPlane](https://github.com/Caoang327/HexPlane), [TiNeuVox](https://github.com/hustvl/TiNeuVox) and [depth-diff-gaussian-rasterization](https://github.com/ingra14m/depth-diff-gaussian-rasterization). The editing stage follows [Tune-A-Video](https://github.com/showlab/Tune-A-Video) and uses [Stable Diffusion](https://github.com/Stability-AI/stablediffusion). We thank the authors of these projects.

## License

This repository ships the Apache License 2.0 in [`LICENSE.md`](LICENSE.md), inherited from 4DGaussians, which covers the code here. The submodules (`depth-diff-gaussian-rasterization`, `simple-knn`) are under their own licences, which still apply.
