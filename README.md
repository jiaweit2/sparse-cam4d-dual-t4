# SparseCam4D: Spatio-Temporally Consistent 4D Reconstruction from Sparse Cameras

### [Project page](https://inspatio.github.io/sparse-cam4d/) | [Paper](https://arxiv.org/abs/2603.26481)

> **[SparseCam4D: Spatio-Temporally Consistent 4D Reconstruction from Sparse Cameras](https://arxiv.org/abs/2603.26481v1)**,
> Weihong Pan, Xiaoyu Zhang, Zhuang Zhang, Zhichao Ye, Nan Wang, Haomin Liu, Guofeng Zhang
> **Zhejiang University**, **Inspatio Research**
> **CVPR 2026**

This is a dual-T4 adaptation of the [official SparseCam4D implementation](https://github.com/inspatio/sparse-cam4d). It retains the VGGT + ViewCrafter pipeline, original scene layout, 4D Gaussian/HexPlane model, losses and evaluation.

**PP02 from four MP4s with Wan Enhanced:** use the [separate dual-T4 launcher](#pp02-wan-enhanced-on-two-t4s) below. Skip the ViewCrafter installation and PNG workflow for this path.

## PP02 Wan Enhanced on two T4s

[`scripts/pp02_enhanced.py`](scripts/pp02_enhanced.py) runs the pinned native
[`jiaweit2/sparse-cam4d`](https://github.com/jiaweit2/sparse-cam4d) video pipeline.
It selects `SPARSECAM4D_GPU_PROFILE=dual-t4`, `arc150` and, by default,
`wan-enhanced`: four real cameras and eight virtual poses in each of three
gaps (24 virtual). The arc is calibrated, not a forced 150-degree orbit.
Only native `run.py` manages its Python, CUDA, VGGT, Wan and training dependencies.
Don't activate the ViewCrafter environment or launch two trainers.

### Bring the exact source to the GPU host

Use a native Git checkout at
[`cdb5a8fff82a77e54b2fb50c1e06fe11e8b0f4b6`](https://github.com/jiaweit2/sparse-cam4d/commit/cdb5a8fff82a77e54b2fb50c1e06fe11e8b0f4b6)
as `--source`, or make a small, self-contained Git bundle on the machine
with that checkout. No push or access to the native repository from the
GPU host is required. If you need a fresh copy, fetch just the pinned
revision into a **new** directory without checking out the tracked videos:

```bash
native="$HOME/pp02-native-source"
mkdir "$native" &&
    git -C "$native" init -q &&
    git -C "$native" remote add origin https://github.com/jiaweit2/sparse-cam4d.git &&
    git -C "$native" fetch --depth=1 --filter=blob:none origin \
        cdb5a8fff82a77e54b2fb50c1e06fe11e8b0f4b6 &&
    git -C "$native" sparse-checkout set --no-cone '/*' '!/4DGS/' &&
    git -C "$native" checkout --detach FETCH_HEAD
```

```bash
python3 scripts/pp02_enhanced.py --source "$native" \
    --export-source "$HOME/pp02-native.bundle"
```

Transfer **only** `scripts/pp02_enhanced.py` and `pp02-native.bundle` as
code. The export uses a new parentless commit of the pinned runtime files
and Git submodule references, not the native repository's history, `4DGS/`,
local edits, weights or outputs. Do **not** bundle the original branch or
copy its `.git` directory: it contains recordings. The launcher checks the
code tree before using an isolated checkout under `--work-dir`; it never
updates or bootstraps the source checkout. Keep the bundle available for reuse.

### Check input, then try the hardware

Use x86-64 Ubuntu 22.04/24.04, Python 3 with `pip`, Git,
matching GCC/G++ 9-13, CA certificates, an NVIDIA driver compatible with CUDA
12.4 and HTTPS access for packages, the pinned VGGT submodule and any
uncached weights. Provide **two free Tesla T4s**. Each has about 15 GiB
of independent VRAM, not a pooled 30 GiB. Native checks require at least
14 GiB total and 13.5 GiB free on **each** card.
The launcher preserves a two-device `CUDA_VISIBLE_DEVICES` assignment
(default `0,1`) and targets compute capability 7.5. VGGT splits timestamps
between cards using one calibration. Wan places its FP16 transformer on GPU 0
and FP32 VAE on GPU 1. Training pairs the real anchor on GPU 0 with a partner
on GPU 1 and applies one shared optimizer update on GPU 0.

Mount persistent writable disk **outside the source and recordings**.
For an empty cache budget 40 GB for native setup/builds plus 40.12 GB for
the Wan preset including VGGT and AlexNet. Allow about **15 GB more for the
trial** and **88 GB more for a separate 114-frame Enhanced run**. The
launcher estimates uncompressed 720p targets, correspondence arrays, masks
and checkpoint space, credits cached files/partial downloads, and adds
budgets sharing one filesystem before GPU launch. Compression, checkpoints
and provider quotas vary; `df` cannot see every quota. Don't rely on
`/kaggle/working`, temporary notebook disk or a single Kaggle session for
the full job. Native model verification still checks SHA-256.

On the host, supply the videos separately. Use a directory with **only**
one `pp_02_back_to_mat_0[2-5]_*.mp4` for each camera 02, 03, 04, 05,
in that physical order. If starting with the five-camera folder, explicitly
select those four once with persistent links (camera 01 stays untouched):

```bash
originals=/mnt/input/pp_02_back_to_mat
videos=/mnt/persistent/pp02-02-05
mkdir "$videos" && ln -s "$originals"/pp_02_back_to_mat_0[2-5]_*.mp4 "$videos/"
```

From the directory containing the transferred script, in Bash:

```bash
export SPARSECAM4D_MODEL_DIR=/mnt/persistent/models  # or reuse a writable native model cache
pp02=(python3 pp02_enhanced.py --source "$HOME/pp02-native.bundle" "$videos"
      --work-dir /mnt/persistent/pp02-work --output-root /mnt/persistent/results)
"${pp02[@]}" --check-input
```

This checks all four videos on CPU (may install decoder packages; no models
or scene). Confirm `cam00` through `cam03` map to 02 through 05 and check
physical order and content synchronization yourself. For a direct local
checkout, substitute its path for the bundle and use the script's actual
path. Without overrides the model and result directories are `models/` and
`results/` under `--work-dir`. Keep the work path free of spaces.

```bash
"${pp02[@]}" --smoke
```

This is **real inference**, not a quick import check: 17 synchronized
frames at the native 1280x720 PP02 size, all 24 virtual poses, 24 temporal
and 51-102 spatial Wan calls, then four training iterations with a one-step
warmup. Step two pairs a real frame with a same-time virtual view containing
measured pixels and admitted Wan texture. The trainer isolates the admitted
generated pixels and requires a finite, nonzero contribution to the Gaussian
base-color (DC) gradient. Measured pixels alone cannot pass.

Native checks the scene-specific `model/smoke.json` receipt for finite results,
nonzero peak allocations on **both** cards, measured and admitted pixel counts
and a positive `wan.generated_dc_nonzero`. Check the logs for calibration,
coverage and per-device memory. **Passing proves the generated texture reaches
training, not that it improves quality.** It does not guarantee that later
densification will fit or predict the full runtime. The trial is
fresh-only in `pp02-02-05-wan-enhanced-smoke`; choose another `--output-root`
to repeat. It cannot take `--frames`, `--resume` or a comparison mode.

### Full run and recovery

```bash
"${pp02[@]}" --run
# Only after interruption, with unchanged inputs, paths, mode and frame limit:
"${pp02[@]}" --resume
```

The full run uses all frames and native 30,000-step training, writing
`pp02-02-05-wan-enhanced/model/chkpnt30000.pth` under the results root.
For the 114-frame capture, plan for 240 temporal and 342-684 spatial calls.
Keep the complete capture, links and original recordings for native resume,
including `preprocess/wan-progress/` (verified temporal camera/windows and
spatial timestamps) and checkpoint receipts. Never edit `capture.json` or
point a new job at an old scene.
`--frames N` selects an explicit prefix of at least two frames and adds
`-Nf` to the scene name; it does **not** bound training.

For a separate comparison use `--run --mode real` (four real cameras only),
`--run --mode consensus` (24 projected views, no generation), or
`--run --mode wan` (temporal Wan only). Each mode uses a distinct
`pp02-02-05-<mode>` scene. Repeat that `--mode` on `--resume`. `real` and
`consensus` need only the 5.03 GB VGGT model. The launcher sets the profile
and mode explicitly rather than inheriting ambient `SPARSECAM4D_*` tuning.

Offline launcher tests: `python3 -m unittest discover -s tests -p 'test_pp02_enhanced.py' -v`.

## Get started

### Environment

This code is built upon [4d-gaussian-splatting](https://github.com/fudan-zvg/4d-gaussian-splatting) and [4DGaussians](https://github.com/hustvl/4DGaussians). To set up the environment, please run:

```shell
conda env create --file environment.yml
conda activate sparse4d
python -m pip install ninja seaborn einops
```

Use a CUDA toolkit with `nvcc` compatible with your PyTorch build. The rasterizer builds from this checkout on first import. On a notebook with a compatible CUDA PyTorch environment and the other training dependencies already installed, build the local extensions from the repository root:

```shell
export TORCH_CUDA_ARCH_LIST=7.5  # Tesla T4
export MAX_JOBS=2
python -m pip install ninja seaborn einops
python -m pip install --no-build-isolation ./simple-knn ./pointops2
```

### Data preparation

We provide a demo dataset on [HuggingFace](https://huggingface.co/datasets/panwh/SparseCam4D/tree/main).

The expected data layout is:

```
balloon1/
├── depth/
│   ├── cam01/              # per-frame depth maps for training camera cam01 (*.npy)
│   ├── cam06/              # per-frame depth maps for training camera cam06 (*.npy)
│   ├── cam10/              # per-frame depth maps for training camera cam10 (*.npy)
│   ├── cam01.mp4           # depth video visualization
│   ├── cam06.mp4
│   └── cam10.mp4
├── images/                 # all input images, named as <cam>_<time>.png
├── preprocess/
│   ├── time_0000/
│   │   ├── diffusion/      # pseudo-view images generated by ViewCrafter at t=0
│   │   └── sparse/0/       # COLMAP sparse reconstruction at t=0 (cameras.bin, points3D.ply, ...)
│   ├── time_0001/
│   │   └── diffusion/      # pseudo-view images at t=1
│   └── ...                 # time_0002 ~ time_0099, each with diffusion/
├── sfm_transforms_extend.json   # camera intrinsics + extrinsics for all views and timestamps
├── vc_roma_sfm_300.ply          # initial point cloud (SfM + RoMa dense matching)
├── transforms_train.json        # camera poses for training split
└── transforms_test.json         # camera poses for test split
```

**Depth maps** are estimated by [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) on the training-camera videos.

**Pseudo-view images** under `preprocess/time_*/diffusion/` are synthesized by [ViewCrafter](https://github.com/Drexubery/ViewCrafter) from training cameras to cover additional viewpoints at each timestamp with sparse camera poses estimated by [VGGT](https://github.com/facebookresearch/vggt).

> **Note:** For full data preparation pipeline, please refer to [preprocess](preprocess/README.md).

### Running

#### PP02 and Cookie 03: two T4s, 25 DDIM steps

Use a writable checkout with the training extensions above and the [preprocessing dependencies and weights](preprocess/README.md#11-model-checkpoints). Put the six checkpoints together under `weights` using the filenames in that table. From the repository root, run the following in a shell. Adjust the input paths to your Kaggle mounts. The source scene must contain synchronized 1280x720 PNGs under `images/`, e.g. `cam01_0000.png`.

```bash
set -eo pipefail
export CUDA_VISIBLE_DEVICES=0,1 TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=2
scene=pp02                   # or cookie03
steps=25                     # use 50 for the original DDIM step count
source_scene=/kaggle/input/my-scenes/$scene
weights=/kaggle/input/my-weights
data_root=/kaggle/working/data-$steps
root=$data_root/$scene
model=/kaggle/working/$scene-$steps
mkdir -p "$root"
ln -s "$source_scene/images" "$root/images"
python scripts/dual_t4_profile.py --scene "$scene" --root "$root" \
    --weights "$weights" --model-path "$model" --ddim-steps "$steps"
python preprocess/preprocess.py --config "$root/preprocess.yaml" --gpu_ids 0 1 \
    2>&1 | tee "$root/preprocess.log"
python train.py --config "$root/train.yaml" --train_gpus 2
```

Run setup once per fresh output directory; the generator won't overwrite existing configs. For an already prepared scene, use its `train.yaml` directly. The 25-step setting halves the number of DDIM iterations, **not** the entire runtime, and can change synthesis quality. Ordinary preprocessing configs still default to 50 steps. To use one T4, set `CUDA_VISIBLE_DEVICES=0`, `--gpu_ids 0` and `--train_gpus 1`.

| Profile | Timestamps (inclusive) | ViewCrafter clips | Training images |
|---|---|---:|---:|
| `pp02` | 0000–0113 | 228 | 2,850 |
| `cookie03` | 0000–0203 | 408 | 5,100 |

Both profiles use `cam01`, `cam02`, `cam04` in that order and leave `cam03` and `cam05` untouched. Each timestamp uses two adjacent-camera clips of 25 frames at 1024x576, sharing one endpoint. Of 49 trajectory positions, training uses the three real cameras and 22 synthetic views (`camera_downsample: 2`). The profiles keep 1280x720 training and output, 30,000 iterations, global batch size 2, RoMa + SfM initialization, aligned depth, distortion fields and the original loss weights. No timestamps are dropped.

For evaluation **with original train/test pose files and held-out images**, continue in the same shell:

```bash
ln -s "$source_scene/transforms_train.json" "$root/transforms_train.json"
ln -s "$source_scene/transforms_test.json" "$root/transforms_test.json"
case "$scene" in pp02) frames=114 ;; cookie03) frames=204 ;; esac
python scripts/postprocess_pose_sfm2ours.py --model_path "$model" --data_root "$data_root" \
    --scene "$scene" --anchor_cam cam01,cam02,cam04 --frame-count "$frames"
python render.py --config "$root/train.yaml" --skip_train --iteration 30000
```

#### Other scenes and training controls

**Kaggle: one scene on two Tesla T4s**

Select the two-T4 accelerator. Use a writable checkout and set `ModelParams.source_path` and `ModelParams.model_path` in `configs/nvidia/balloon1.yaml` to absolute paths (e.g. the prepared scene under `/kaggle/input` and `/kaggle/working/balloon1` for output). Keep `batch_size: 4` for the original four-view update. From the repository root:

```shell
export CUDA_VISIBLE_DEVICES=0,1
export TORCH_CUDA_ARCH_LIST=7.5
export MAX_JOBS=2
python -c 'import torch; print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'

# Only for raw synchronized frames, after configuring the preprocessing weights and paths:
python preprocess/preprocess.py --config preprocess/configs/balloon1.yaml --gpu_ids 0 1

# For an already prepared scene, start here:
python train.py --config configs/nvidia/balloon1.yaml --train_gpus 2
```

Run **one** training process, not `torchrun` or two independent trainers. Each device renders and backpropagates alternating views of the same global batch (minimum two views). Gradients use the global batch size, including for odd batches. GPU 0 combines them and owns Adam, the camera poses, densification/pruning, evaluation and checkpoints. `--train_gpus 1` is the default. See [preprocessing](preprocess/README.md#4-running-the-pipeline) for single-device and multi-device options.

Each card must fit its own working set; two 16 GB cards do **not** act as one 32 GB card. Dual training keeps FP32 parameters and gradients and transfers active spherical harmonics. It estimates headroom independently, budgeting at least 3 GiB of reserve on GPU 0 and 2 GiB on GPU 1. It skips HexPlane recomputation when the full pass is estimated to fit, otherwise checkpointing adaptive point chunks. Use `--deformation_chunk 65536` for fixed chunks or `0` to disable recomputation. Large clouds, rasterization buffers and topology changes can still exhaust memory. No resolution, point limit, clip length or iteration count is reduced automatically.

Dual training transfers opaque RGB as bytes from two loader workers (up to 256 MiB of cached real images each). Each device caches fixed real-image SSIM statistics within a fraction of its headroom and clears them before densification. Logs under `<model_path>/log/` report iterations/s, views/s and per-GPU peak allocated/reserved and current free memory every 500 iterations and at the end. Compare the same scene and step count, including the densification phase. Use the stage totals in `preprocess.log` rather than adding overlapping worker times.

Resume an intermediate checkpoint with the same scene, camera order, batch size and config:

```shell
python train.py --config configs/nvidia/balloon1.yaml --train_gpus 2 \
    --start_checkpoint /kaggle/working/balloon1/chkpnt7000.pth
```

Intermediate saves precede the optimizer step, so resume replays that batch. New checkpoints include the learned camera poses, environment optimizer (if enabled) and GPU 0 RNG state. Older checkpoints lack this extra state. Floating-point reduction order can differ from serial training.

Run `python -m unittest discover -s tests -v` for focused checks. The two-device optimizer and native rasterizer checks require two visible CUDA GPUs and the training environment; they skip on a CPU host. T4 peak memory, end-to-end quality and speedup have not been measured. A 6–8 hour run is a goal, not a benchmark.

**1. Training**

Edit the `source_path` and `model_path` fields in the config file, then run:

```shell
python train.py --config configs/nvidia/balloon1.yaml
```

**2. Pose alignment (before evaluation)**

The SfM camera poses are in a different coordinate system from the original dataset poses. Before evaluating on test cameras, align the poses. Set `model_path` to the training output and `data_root` to the parent of `balloon1/` containing the original train/test transforms:

```shell
python scripts/postprocess_pose_sfm2ours.py \
    --model_path "$model_path" --data_root "$data_root" \
    --scene balloon1 \
    --anchor_cam cam01,cam06,cam10
```

This saves `sfm_transforms_to_ours.json` under `$model_path/pose/`.

**3. Rendering and evaluation**

```shell
python render.py --config configs/nvidia/balloon1.yaml --skip_train --iteration 30000
```

## Acknowledgements

This project builds upon the following excellent works:

- [4d-gaussian-splatting](https://github.com/fudan-zvg/4d-gaussian-splatting) — 4D Gaussian Splatting codebase
- [4DGaussians](https://github.com/hustvl/4DGaussians) — HexPlane-based dynamic Gaussian representation
- [ViewCrafter](https://github.com/Drexubery/ViewCrafter) — video diffusion model for novel-view synthesis used in pseudo-view generation
- [VGGT](https://github.com/facebookresearch/vggt) — feed-forward 3D reconstruction for camera pose estimation
- [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) — temporally consistent monocular depth estimation

## BibTex

```bibtex
@article{pan2026sparsecam4d,
  title={SparseCam4D: Spatio-Temporally Consistent 4D Reconstruction from Sparse Cameras},
  author={Pan, Weihong and Zhang, Xiaoyu and Zhang, Zhuang and Ye, Zhichao and Wang, Nan and Liu, Haomin and Zhang, Guofeng},
  journal={arXiv preprint arXiv:2603.26481},
  year={2026}
}
```
