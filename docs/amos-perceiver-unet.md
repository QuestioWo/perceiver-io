# AMOS22 segmentation: 2026 revisit

This branch (`modernise-2026`) ports the fork to current PyTorch and adds a new model and training pipeline for
the AMOS22 abdominal multi-organ dataset (CT + MRI, 15 organs). It builds on the 2023 Level 4 project
"Application of Perceiver IO Network to Abdominal Multi-Class, Multi-Modality Medical Image Segmentation",
which scored a Dice of 0.0114 on the AMOS22 leaderboard.

## What changed

### Port (all models)

* PyTorch 2.14 (CUDA 13.0 build; RTX 50xx / sm_120 needs CUDA >= 12.8), Lightning 2.6, torchmetrics 1.9,
  Python 3.12, managed with `uv` (`uv sync --extra legacy`).
* Attention uses `torch.nn.functional.scaled_dot_product_attention` (fused flash / memory-efficient kernels).
  The attention matrix is no longer materialised, which matters for Perceiver IO decoders with 10^5-10^6 queries.
  Verified numerically identical to the previous einsum implementation.
* `fairscale` (unmaintained) replaced by `torch.utils.checkpoint` for activation checkpointing.
* bf16 autocast works (the 2023 fp16 runs produced NaNs).

### Fixes to the 2023 slab model (`perceiver/model/segmentation/segmentation.py`)

* **Image/label misalignment.** Since commit `262b6bf` (17 Feb 2023) the slab loop read the *input* from slice 0
  while the *labels* (and the inference output) were taken from `slabs_start`. Every later run (parameter search,
  ablations, multi-modality comparison, final full-scan model) therefore trained the network to predict the labels
  of slices `slabs_start..` from the image `slabs_start` slices above them (80 slices for the partial runs, 40 for
  the full-scan model). This alone explains near-zero Dice and the "ghost" organs predicted where there is no
  scan data. Fixed, with a regression test (`tests/segmentation/test_slab_mapper.py`).
* **Decoder queries.** The output query array was a free parameter per output voxel (262,144 x 16 = 4.19 M of the
  4.47 M parameters), i.e. a fixed atlas independent of the image. Queries are now built from the input slab
  (pixel values + Fourier position) plus a slice embedding (`query_mode="input"`, the default; `"learned"`
  reproduces 2023).
* Attention widths: the 2023 configuration used 4 query/key/value channels (2 per head). Defaults in `mapper.py`
  now use 64-128 (the 2023 dictionary is kept as `DISSERTATION_BASELINE_2023`).
* Recursive slices are fed back scaled to [0, 1] instead of as raw class indices 0-15.

### New: Perceiver U-Net (`perceiver/model/segmentation/perceiver_unet.py`)

The design proposed as future work in the dissertation: Perceiver IO inside a U-Net.

```
 patch 128^3 ──► conv stem ─► stage0 (32ch, 128^3) ───────────────────────────────► dec0 ─► logits
                                stage1 (64ch, 64^3) ────────────────────────► dec1 ──┘
                                  stage2 (128ch, 32^3) ──┬──────────► dec2 + WRITE ──┘
                                    stage3 (256ch, 16^3) ┼──► dec3 + WRITE ─┘
                                      stage4 (320ch, 8^3) ┴► WRITE ─┘
                                             │ READ (cross-attention, 37k tokens)
                                             ▼
                                latent array 256 x 384 ── 6 self-attention layers
```

* **Read**: 256 latents cross-attend to the voxel tokens of encoder stages 2-4 (features + 3D Fourier
  position, per-scale embedding), then 6 latent self-attention layers. Linear in the number of tokens.
* **Write**: at decoder stages 4, 3, 2 every voxel queries the latents with its own features and position
  (input-conditioned Perceiver IO output queries) and adds the projected answer to its features. The projection is
  zero-initialised, so training starts from a plain U-Net and learns how much global context to use.
* Residual conv encoder/decoder with instance norm and deep supervision (4 output scales).
* 42.3 M parameters; `--no-perceiver` gives the same network without the latent memory (27.1 M), the ablation
  baseline.

Measured on an RTX 5070 (12 GB), 128^3 patches, batch 2, bf16: 287 ms/iteration with `torch.compile`
(345 ms without), 7.5-9 GB. The Perceiver adds ~2% time over the conv-only network. Reading/writing at stage 1
(64^3 = 262k tokens) does not fit in 12 GB.

### New: data pipeline and training (`perceiver/data/segmentation/amos.py`, `gpu_augment.py`)

Replaces affine co-registration to a template + resize to 256x256x220 + per-scan min-max scaling with:

* reorientation to LPS, crop to the body, resampling to 1.5 mm isotropic (B-spline images, label-linear labels);
* CT kept in HU and normalised with training-set foreground statistics (clip 0.5/99.5 percentiles, z-score);
  MRI z-scored per scan inside the body;
* exact inverse mapping of predictions to the original scan grid (each original voxel is sampled at its physical
  position on the 1.5 mm grid; tested for flipped/permuted orientations and thick-slice spacing changes). A perfect
  1.5 mm prediction mapped back scores Dice 0.971 / NSD(1 mm) 0.995, so the 1.5 mm grid is not the limiting factor;
* random 128^3 patches with 1/3 foreground oversampling; batched GPU augmentation (rotation, scaling, noise,
  blur, brightness, contrast, simulated low resolution, gamma; no mirroring because of left/right classes);
* loss: cross-entropy + soft Dice (equal weights, batch Dice, background excluded), deep supervision;
* AdamW, linear warm-up then poly decay, gradient clipping, bf16, `torch.compile`;
* sliding-window validation on a fixed CT+MRI subset during training; resumable atomic checkpoints;
* official AMOS split: train on `training` (200 CT + 40 MRI), evaluate on `validation` (100 CT + 20 MRI).
  The 2023 runs trained on 70% of `training` only.

## Running

Large data lives on the Windows drives, not in the WSL disk image:

| what | where |
|---|---|
| downloaded archive (24.2 GB, includes unlabelled test images) | `C:\datasets\amos22\amos22.zip` |
| extracted labelled data (`imagesTr/Va`, `labelsTr/Va`, `dataset.json`) | `D:\datasets\amos22` (`/mnt/d/datasets/amos22`) |
| preprocessed cache | `C:\datasets\amos22_prep_1.5mm` (`/mnt/c/datasets/amos22_prep_1.5mm`) |
| runs (checkpoints, TensorBoard, metrics) | `D:\ml_runs\perceiver-amos` (`/mnt/d/ml_runs/perceiver-amos`) |

```bash
uv sync --extra legacy                     # environment (.venv)

# 1. preprocess (8.5 min with 8 workers; 6.3 GB output)
.venv/bin/python -m perceiver.scripts.segmentation.preprocess_amos \
    --raw-dir /mnt/d/datasets/amos22 --out-dir /mnt/c/datasets/amos22_prep_1.5mm --workers 8

# 2. train (resumes automatically; Ctrl-C / SIGTERM saves a checkpoint)
.venv/bin/python -m perceiver.scripts.segmentation.train_perceiver_unet \
    --data-dir /mnt/c/datasets/amos22_prep_1.5mm --run-dir /mnt/d/ml_runs/perceiver-amos/pu_100k --iterations 100000
#    ablation: same with --no-perceiver and another --run-dir

# 3. evaluate on the official validation split in original geometry
.venv/bin/python -m perceiver.scripts.segmentation.evaluate_perceiver_unet \
    --run-dir /mnt/d/ml_runs/perceiver-amos/pu_100k --data-dir /mnt/c/datasets/amos22_prep_1.5mm \
    --raw-dir /mnt/d/datasets/amos22 --hd95

# progress
.venv/bin/tensorboard --logdir /mnt/d/ml_runs/perceiver-amos
```

### Experiment queue (pause / resume)

All experiments run from one queue, `scripts/amos/jobs.json` (train, then evaluate, job by job), as the systemd user
service `amos-queue`, controlled with `scripts/amos/amosctl` or the shortcuts in the Windows desktop folder
**AMOS training** (Pause training / Resume training / Training status / TensorBoard):

```bash
scripts/amos/amosctl status    # state and progress of every job
scripts/amos/amosctl pause     # saves a checkpoint and stops within seconds, freeing the GPU; stays paused
scripts/amos/amosctl resume    # continues from the last checkpoint (and keeps WSL alive while it runs)
scripts/amos/amosctl log       # follow the log (/mnt/d/ml_runs/perceiver-amos/queue.log)
scripts/amos/amosctl install   # (re)install the systemd units (done once)
```

* jobs.json is re-read before each job: jobs can be added, reordered or disabled (`"enabled": false`) at any time.
* A run directory with `DONE` (or `FAILED`) is skipped; delete the marker to redo that step.
* A crashed step is retried (training resumes from `last.pt`, at most ~11 minutes of work lost); after three
  crashes without progress the job is marked `FAILED` and the queue moves on.
* The queue and TensorBoard start with WSL, unless paused (`PAUSED` file in the runs dir).
* Core dumps are disabled for the service: one PyTorch crash wrote an 18 GB dump to `C:` (WSL crash capture).

Evaluation uses the final weights (`last.pt`), not the checkpoint with the best validation score, so the
validation-split numbers are not inflated by checkpoint selection on the same split.

Measured on the full data (RTX 5070, 48 GB WSL): 3.1 iterations/s (about 9 h per 100k-iteration run including
validation), 10.5 GB GPU memory, about 20 GB RAM (all 240 training cases are held in RAM as float16, 12.4 GB, shared
with the data-loader workers), no data-loading stalls.

Data notes: the official split is 200 CT + 40 MRI (training) and 100 CT + 20 MRI (validation). Bladder and
prostate/uterus are labelled in only 2 of the 60 MRI scans (the MRI field of view usually stops above the pelvis);
an organ absent from both prediction and label is left out of that case's mean, a false prediction scores 0. The
archive's `labelsTs` folder is empty: test-set scores need the AMOS leaderboard (grand-challenge.org).

Tests: `.venv/bin/python -m pytest tests/segmentation`.

## Experiment plan (jobs.json)

| # | job | question |
|---|---|---|
| 1 | `perceiver_unet_100000` | Perceiver U-Net, recipe v1 |
| 2 | `conv_unet_100000` | what does the Perceiver add? (same network without it) |
| 3 | `pu_mirror_swap_100000` | does left-right mirroring help, naming kidneys/adrenals by side of the body (labels swapped)? |
| 4 | `pu_mirror_noswap_100000` | ... or naming them by anatomy (labels not swapped, as nnU-Net does)? |
| 5 | `pu_posquery_100000` | decoder queries built from position only (image-independent, as the 2023 model's) vs from features |
| 6 | `pu_bottleneck_100000` | Perceiver only at the 8^3 bottleneck vs at three scales |
| 7 | `nnunet_resencm` | reference: nnU-Net v2 ResEnc M (official code, 3d_fullres, 1000 epochs, same split) |
| 8 | `slab2023_legacy` | the 2023 dissertation model as it was run (misalignment included), 8 h |
| 9 | `slab2023_fixed` | ... with the misalignment fixed: what did the bug cost? |
| 10 | `slab2023_modern` | ... plus usable attention widths, image-conditioned queries, all 240 scans |

Then: a future-work write-up from these results (`docs/amos-future-work.md`) and training of the resulting models.

Notes on choices:
* Translation is already part of training: every patch is cut at a random position (a third centred on a random
  organ voxel), and the Perceiver's position encoding is relative to the patch, so the network cannot learn an
  average organ position (the 2023 model's failure mode, through its learned per-voxel output queries).
* Mirroring is off in recipe v1 because AMOS has left/right classes; jobs 3-4 test the two consistent ways to
  mirror. Either way real scans satisfy both naming rules; mirroring removes one of the two cues.
* Loss: cross-entropy + batch soft Dice with deep supervision (nnU-Net's), unchanged. The organs that lag
  (adrenal glands, oesophagus, gallbladder, duodenum) are small; per-organ validation Dice is in TensorBoard.

### nnU-Net reference setup

`~/code/nnunet-amos` (own venv: nnunetv2 2.8.1, torch 2.14 cu130); raw dataset = symlinks
(`scripts/amos/nnunet_setup.py`), preprocessed data on `C:\datasets\nnunet_preprocessed`, results inside the job's
run dir. One fold reproduces the official split (train 240 / validate 120). CT and MRI share one channel, so every
scan is z-scored individually. `scripts/amos/nnunet/nnUNetTrainer_AMOSQueue.py` is the default trainer with a
checkpoint every 5 epochs and on SIGTERM, so the queue can pause it. Its validation predictions are scored with the
same code as the other models (`evaluate_perceiver_unet.py --predictions-dir`).

Plan chosen by nnU-Net (ResEnc M planner): 2.0 x 0.71 x 0.71 mm spacing (median scan 225 x 560 x 562 voxels),
patch 64 x 160 x 160, batch 2. Preprocessed data: 39 GB on `C:` (blosc2; random patch reads ~70 ms per worker
through WSL, far faster than training needs). Preprocessing needs ~9 GB RAM per worker: use `-np 2`.

### 2023 slab model jobs (8-10)

The dissertation pipeline, reproduced: `scripts/amos/slab2023_preprocess.py` co-registers every scan to the 2023
template with the 2023 code (affine mutual-information registration onto a 256 x 256 x 220 grid of 2.14 x 2.14 x
3.87 mm; 46 s and 3 GB per scan; 360 scans in ~1.5 h with 3 workers; output on `D:\datasets\amos22_slab2023`).
The 2023 template builder needed ~30 GB of RAM (it upsampled the largest scan to the finest spacing in the dataset
first), so the same grid is computed directly; a test checks it against the 2023 builder.
`train_slab2023.py` trains one of three variants for 8 hours of training time (Lightning's Timer, kept across
pauses), with the 2023 optimiser (AdamW, lr 5e-4), fp32/TF32, one full scan per step. `predict_slab2023.py` maps
predictions back through each scan's inverse registration and scores them with the same evaluator as the others.

| variant | misalignment | queries / attention widths | training scans |
|---|---|---|---|
| `legacy` | yes (inputs 40 slices = 155 mm above their labels) | learned per voxel / 4 channels | 2023 split: 168, all CT |
| `fixed` | no | learned per voxel / 4 channels | 2023 split: 168, all CT |
| `modern` | no | from the image / 64-128 channels, dropout 0.1 | all 240 (CT + MRI) |

Two more 2023 findings from setting this up:
* **The "CT + MRI" model never saw an MRI scan.** The 2023 train split is the first 70% of `dataset.json`'s
  training list, which is sorted by case id; the 40 MRI scans (ids 500+) all fell into the held-out 30%.
* **The 2023 template caps accuracy.** Sending ground-truth labels through the template and back (perfect
  predictions) gives Dice 0.84-0.90 on the first cases, against 0.97 for the 1.5 mm pipeline of the other models.

## Reference points (AMOS22)

Public post-challenge leaderboards on grand-challenge.org (test set, ranked by mean of DSC and NSD), as of
December 2026:

| leaderboard | 1st place DSC / NSD | 10th place DSC / NSD | 2023 dissertation entry |
|---|---|---|---|
| CT & MRI (240 test scans) | 0.899 / 0.820 | 0.855 / 0.744 | 15th of 15: DSC 0.016, NSD 0.007 (mean 0.0114) |
| CT only (200 test scans) | 0.918 / 0.841 | 0.911 / 0.832 | 45th of 47: DSC 0.079, NSD 0.021 (mean 0.0496) |

The original challenge (Aug 2022) was won in both tasks by team Organoids (DKFZ, nnU-Net extensions).
`evaluate_perceiver_unet.py --hd95` also reports NSD; AMOS does not document its tolerance, 1 mm is assumed
(as in FLARE21, whose ranking scheme AMOS uses), so treat the NSD comparison as approximate.


* 2023 dissertation model: leaderboard mean(DSC, NSD) 0.0114 (DSC 0.016), 0.022 Dice on its own held-out split.
* nnU-Net and its residual-encoder variants: Dice about 0.915-0.926 on AMOS22 (nnU-Net Revisited, MICCAI 2024,
  5-fold cross-validation, full resolution). The 1.5 mm grid used here costs some accuracy on thin structures
  (adrenal glands, esophagus) in exchange for 192 mm patches that fit a 12 GB GPU.
