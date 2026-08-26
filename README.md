# HperRED

Official anonymous implementation of HperRED for dense event-stream representation
learning and downstream event-camera perception.

This review repository contains the code needed for:

- DINOv3-based event encoder pretraining;
- DSEC and DDD17 semantic segmentation;
- DSEC and MVSEC metric depth estimation;
- N-Caltech101 classification;
- qualitative visualization of the released best checkpoints.

The submission intentionally excludes optical flow, few-shot experiments, exploratory
probes, and unrelated upstream training utilities. The retained copies of DINOv3,
EoMT, and Depth Anything V2 contain only the runtime modules required by the
experiments above.

## 1. Repository layout

```text
HperRED/
├── HperRED/
│   ├── dataset/          # pretraining, DSEC-Seg, and DDD17-Seg datasets
│   ├── downstream/       # segmentation and N-Caltech101 training/evaluation
│   ├── models/           # event encoder, EoMT, and DAv2 model builders
│   ├── pretrain/         # HperRED pretraining
│   └── visualization/    # released-checkpoint qualitative results
├── depth_anything_v2/
│   ├── LICENSE
│   └── metric_depth/     # DSEC/MVSEC depth training and evaluation loop
├── dinov3/               # vendored ViT backbone subset and DINOv3 license
├── eomt/                 # vendored ScaleBlock subset and license
├── splits/               # exact, portable DSEC/MVSEC depth protocols
├── pretrained/           # create locally for public backbone/task-head weights
├── requirements.txt
└── README.md
```

All commands below are run from the repository root.

## 2. Environment

The code was tested on Linux with:

- Python 3.10;
- PyTorch 2.7.0;
- torchvision 0.22.0;
- CUDA 12.6.

Create the environment:

```bash
conda create -n hperred python=3.10 -y
conda activate hperred
export PYTHONHASHSEED=0

# Select the PyTorch command appropriate for your CUDA installation.
pip install torch==2.7.0 torchvision==0.22.0 \
  --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
```

`xformers` is optional. Depth code prints `xFormers not available` and falls back
to standard PyTorch attention when it is not installed.

Verify the installation without loading any dataset:

```bash
python -c "import torch, HperRED; print(torch.__version__, HperRED.__file__)"
python HperRED/pretrain/pretrain_ddp.py --help
python HperRED/downstream/transfer_dsec_eomt.py --help
python HperRED/downstream/transfer_ddd17_eomt.py --help
python HperRED/downstream/transfer_ncaltech101_cls.py --help
python depth_anything_v2/metric_depth/train_dsec_HperRED.py --help
python depth_anything_v2/metric_depth/train_mvsec_HperRED.py --help
```

## 3. Paths

No workstation-specific path is required. Export the following variables:

```bash
export HPERRED_DATA_ROOT=/path/to/data
export HPERRED_PRETRAIN_DATA_ROOT="${HPERRED_DATA_ROOT}/pretrain-processed"
export HPERRED_DOWNSTREAM_DATA_ROOT="${HPERRED_DATA_ROOT}/downstream"

export HPERRED_CHECKPOINT_ROOT=/path/to/checkpoints
export HPERRED_VFM_ROOT="${HPERRED_CHECKPOINT_ROOT}/vfm"
export HPERRED_VFM_BEST_ROOT=/path/to/vfm-best
export HPERRED_OUTPUT_ROOT="${HPERRED_CHECKPOINT_ROOT}/outputs"

# Change this only when public pretrained weights are stored outside the repo.
export HPERRED_PRETRAINED_ROOT="$(pwd)/pretrained"
```

Python entrypoints read these values through `HperRED/paths.py`.

## 4. Public pretrained weights

Place the following files in `HPERRED_PRETRAINED_ROOT`:

```text
dinov3_vits16_pretrain_lvd1689m-08c60483.pth
dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth

depth_anything_v2_metric_vkitti_vits.pth
depth_anything_v2_metric_vkitti_vitb.pth
depth_anything_v2_metric_vkitti_vitl.pth

coco_panoptic_eomt_small_640_2x.bin
coco_panoptic_eomt_base_640_2x.bin
coco_panoptic_eomt_large_640.bin
```

`pretrained/` is intentionally not populated in the source archive. Obtain these
files from the official [DINOv3](https://github.com/facebookresearch/dinov3),
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), and
[EoMT](https://github.com/tue-mps/eomt) releases, then keep their filenames as
listed above. DINOv3 code and weights are governed by the license in
`dinov3/LICENSE.md`.

`--event-weight` also accepts a compatible standalone event encoder such as
`ViTL16_Event_Encoder.pth`. The released experiment checkpoints described below
are preferred for exact reproduction. Event-encoder keys must match the selected
architecture exactly; downstream entrypoints do not partially load or infer an
epoch from a pretraining directory.

## 5. Released checkpoint layout

Keep the supplied `vfm-best` tree unchanged and point
`HPERRED_VFM_BEST_ROOT` to its root. The stable aliases used by the code are:

```text
vfm-best/
├── pretraining/
│   ├── vits16_hypergraph_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus3456/
│   ├── vitb16_hg_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus4auto/
│   └── vitl16_hg_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus4auto/
├── seg/
│   ├── dsec/best_{vits,vitb,vitl}/
│   └── ddd17/best_{vits,vitb,vitl}/
├── depth/
│   ├── dsec/best_{vits,vitb,vitl}/
│   └── mvsec/best_{vits,vitb,vitl}/
└── cls/
    └── n-caltech101/best_{vits,vitb,vitl}/
```

Define the event encoders selected by the main downstream runs:

```bash
export VITS_EVENT="${HPERRED_VFM_BEST_ROOT}/pretraining/vits16_hypergraph_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus3456/checkpoints/vits16_Event_Encoder_EP10.pth"
export VITB_EVENT="${HPERRED_VFM_BEST_ROOT}/pretraining/vitb16_hg_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus4auto/checkpoints/vitb16_Event_Encoder_EP12.pth"
export VITL_EVENT="${HPERRED_VFM_BEST_ROOT}/pretraining/vitl16_hg_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus4auto/checkpoints/vitl16_Event_Encoder_EP13.pth"
```

## 6. Data preparation

### 6.1 Pretraining pairs

`DistillDataset` recursively discovers directories containing matching
`images/` and `events/` folders. Image and event filenames must share the same
stem:

```text
pretrain-processed/
├── dataset_a/
│   ├── images/
│   │   ├── 000001.png
│   │   └── 000002.png
│   └── events/
│       ├── 000001.png
│       └── 000002.png
└── dataset_b/
    └── sequence_01/
        ├── images/
        └── events/
```

The main runs sample datasets proportionally to their number of matched pairs.
`DSEC_v2e_noslomo`, `DSEC_v2e_slomo`, and `ME3D` are excluded by default.

### 6.2 DSEC segmentation

```text
downstream/dsec-seg/
├── event_repr_center50/
│   ├── train/<sequence>/<frame>.png
│   └── test/<sequence>/<frame>.png
└── labels/
    ├── train/<sequence>/11classes/<frame>.png
    └── test/<sequence>/11classes/<frame>.png
```

The main protocol resizes to `640×440` and skips the first three labeled frames of
each sequence during training and evaluation. With the released data this produces
8,058 training samples and 2,800 test samples.

### 6.3 DDD17 segmentation

```text
downstream/ddd17-seg/
├── event_repr_causal50_labelnative/
│   ├── train/<sequence>/<frame>.png
│   └── test/<sequence>/<frame>.png
└── labels_6classes/
    ├── train/<sequence>/<frame>.png
    └── test/<sequence>/<frame>.png
```

The label-native split used in the experiments is:

- train: `dir0`, `dir3`, `dir4`, `dir6`, `dir7`;
- test: `dir1`.

Labels are `flat, background, object, vegetation, human, vehicle`; `255` is the
ignore value. The released split contains 15,950 training samples and 3,890 test
samples.

### 6.4 DSEC depth

The exact main-experiment split is included with the repository:

```text
splits/dsec_depth_train.txt.gz          # 19,217 samples
splits/dsec_depth_validation.txt.gz     #  7,167 samples
```

The compressed files are ordinary two-column UTF-8 text. Each line contains:

```text
${HPERRED_DOWNSTREAM_DATA_ROOT}/dsec-depth/<sequence>/events/event_repr/<frame>.png ${HPERRED_DOWNSTREAM_DATA_ROOT}/dsec-depth/<sequence>/disparity/event/<frame>.png
```

Store the generated event images under `events/event_repr/`; paths are expanded
from `HPERRED_DOWNSTREAM_DATA_ROOT` when the dataset is constructed. Plain `.txt`
split files with absolute or relative paths remain supported.

Each DSEC sequence root must contain `calibration/cam_to_cam.yaml`. The code uses
`disparity_to_depth.cams_03` and the main disparity scale `1/256`.

### 6.5 MVSEC depth

The exact main-experiment split is included with the repository:

```text
splits/mvsec_depth_train.txt.gz          #  9,484 samples
splits/mvsec_depth_test.txt.gz           # 20,660 samples
```

Each line contains an event image under `events/event_repr/` and its aligned
depth PNG. The paths use `HPERRED_DOWNSTREAM_DATA_ROOT`, just like the bundled
DSEC split. The main depth scale is `0.01`, with valid metric depth in
`[0.1, 30]` metres.

```text
${HPERRED_DOWNSTREAM_DATA_ROOT}/mvsec-depth/<split>/<sequence>/events/event_repr/<frame>.png ${HPERRED_DOWNSTREAM_DATA_ROOT}/mvsec-depth/<split>/<sequence>/depth/data/<frame>.png
```

The requested MVSEC size is `346×260`; the DAv2 transform rounds each spatial
dimension up to a multiple of 16, so model tensors are `352×272`.

### 6.6 N-Caltech101 classification

Prepare N-Caltech101 as a finite directory dataset:

```text
downstream/n-caltech101-cls/
├── train/<class_name>/*.{png,jpg,jpeg,JPEG}
├── val/<class_name>/*.{png,jpg,jpeg,JPEG}
└── test/<class_name>/*.{png,jpg,jpeg,JPEG}
```

The released protocol combines `train` and `val` for optimization and evaluates
on `test`. The `background_google` directory is excluded, leaving exactly 100
classes. Class names are sorted alphabetically and the same order is enforced for
all splits.

### 6.7 RGB frames for qualitative visualization

Training and metric evaluation use only the event and target paths described
above. The qualitative visualization command additionally requires aligned RGB
frames for segmentation and depth. Keep them in these locations:

```text
${HPERRED_PRETRAIN_DATA_ROOT}/DSEC_v2e_slomo/
├── train/images/<sequence>__frame_<frame>.png
└── test/images/<sequence>__frame_<frame>.png

${HPERRED_DOWNSTREAM_DATA_ROOT}/ddd17-seg/ddd17_seg/data/
└── <sequence>/imgs/img_<frame>.png

${HPERRED_PRETRAIN_DATA_ROOT}/MVSEC/images/
└── <sequence>__frame_<source_frame>.png
```

The DSEC RGB export is shared by DSEC segmentation and depth. The local MVSEC
RGB export may be sparse; when the exact source frame is absent, visualization
selects the nearest available frame from the same sequence and records
`rgb_status: "nearest"` in `manifest.json`. N-Caltech101 has no paired RGB
modality because its input image is the event representation itself.

## 7. Event encoder pretraining

The main pretraining setting uses four GPUs, 100,000 sampled pairs per epoch,
`hypergraph_simple`, hypergraph weight 2, and response weight 0:

```bash
torchrun --standalone --nproc_per_node=4 \
  HperRED/pretrain/pretrain_ddp.py \
  --experiment-id vits16_hperred_ep15 \
  --output-dir "${HPERRED_VFM_ROOT}/pretraining/vits16_hperred_ep15" \
  --data-root "${HPERRED_PRETRAIN_DATA_ROOT}" \
  --arch vits16 \
  --epochs 15 \
  --batch-size 3 \
  --samples-per-epoch 100000 \
  --num-workers 4 \
  --seed 0 \
  --lr 5e-6 \
  --loss-type hypergraph_simple \
  --lambda-hyper-simple 2.0 \
  --lambda-response-simple 0.0
```

The retained pretraining loss is implemented in `HperRED/pretrain/criterion.py`.
The `criterion2` text in supplied checkpoint directory names is a historical run
identifier and is kept unchanged so the released paths remain valid.

Replace `vits16` by `vitb16` or `vitl16` to train another architecture. The
default DINOv3 checkpoint is selected from `HPERRED_PRETRAINED_ROOT`.

Outputs:

```text
<output-dir>/
├── train.log
└── checkpoints/
    ├── <arch>_Event_Encoder_EPXX.pth
    ├── <arch>_TrainState_EPXX.pth
    └── latest.pth
```

Resume with `--resume <output-dir>/checkpoints/latest.pth`.

## 8. Semantic segmentation

The segmentation `--batch-size` is a global batch size and must be divisible by
`--nproc_per_node`.

### 8.1 DSEC full fine-tuning

The following reproduces the main ViT-B optimization schedule:

```bash
torchrun --standalone --nproc_per_node=1 \
  HperRED/downstream/transfer_dsec_eomt.py \
  --experiment-id dsec_vitb_full \
  --output-root "${HPERRED_OUTPUT_ROOT}/seg/dsec" \
  --arch vitb16 \
  --event-weight "${VITB_EVENT}" \
  --protocol full \
  --epoch-num 240 \
  --batch-size 12 \
  --encoder-lr 4e-6 \
  --decoder-lr 1.2e-5 \
  --weight-decay 5e-5 \
  --scheduler-gamma 0.97 \
  --scheduler-epoch 10 \
  --event-root "${HPERRED_DOWNSTREAM_DATA_ROOT}/dsec-seg/event_repr_center50" \
  --label-root "${HPERRED_DOWNSTREAM_DATA_ROOT}/dsec-seg/labels" \
  --width 640 \
  --height 440 \
  --skip-first-per-sequence 3 \
  --seed 0 \
  --eval-protocol both
```

Use `--arch vits16 --event-weight "${VITS_EVENT}"` or
`--arch vitl16 --event-weight "${VITL_EVENT}"` for the other backbones.
For the released ViT-L schedule, additionally use `--epoch-num 180`,
`--encoder-lr 5e-6`, `--decoder-lr 2e-5`, `--scheduler-gamma 0.98`, and
`--scheduler-epoch 12`. Its global batch size remains 12 (the released run used
two GPUs, so invoke `torchrun --nproc_per_node=2`).

Evaluate a released DSEC checkpoint without training:

```bash
python HperRED/downstream/eval_dsec_eomt_protocol.py \
  --checkpoint "${HPERRED_VFM_BEST_ROOT}/seg/dsec/best_vitl/checkpoints/best.pth" \
  --arch vitl16 \
  --num-blocks 4 \
  --event-root "${HPERRED_DOWNSTREAM_DATA_ROOT}/dsec-seg/event_repr_center50" \
  --label-root "${HPERRED_DOWNSTREAM_DATA_ROOT}/dsec-seg/labels" \
  --width 640 \
  --height 440 \
  --skip-first-per-sequence 3 \
  --device cuda:0
```

### 8.2 DDD17 full fine-tuning

```bash
torchrun --standalone --nproc_per_node=2 \
  HperRED/downstream/transfer_ddd17_eomt.py \
  --experiment-id ddd17_vitb_full \
  --output-root "${HPERRED_OUTPUT_ROOT}/seg/ddd17" \
  --arch vitb16 \
  --event-weight "${VITB_EVENT}" \
  --eomt-weight "${HPERRED_PRETRAINED_ROOT}/coco_panoptic_eomt_base_640_2x.bin" \
  --load-eomt-decoder \
  --protocol full \
  --epoch-num 120 \
  --batch-size 32 \
  --encoder-lr 2e-6 \
  --decoder-lr 5e-6 \
  --weight-decay 1e-4 \
  --event-root "${HPERRED_DOWNSTREAM_DATA_ROOT}/ddd17-seg/event_repr_causal50_labelnative" \
  --label-root "${HPERRED_DOWNSTREAM_DATA_ROOT}/ddd17-seg/labels_6classes" \
  --width 704 \
  --height 416 \
  --seed 0 \
  --auto-resume \
  --no-epoch-models
```

DDD17 evaluates the complete test split after every epoch and records both ESS-style
and EoMT-style mIoU in `train.log`. For ViT-S, use `vits16`, `VITS_EVENT`,
the small EoMT weight, and one GPU. The released ViT-L schedule uses
`--arch vitl16 --event-weight "${VITL_EVENT}"`,
`--eomt-weight "${HPERRED_PRETRAINED_ROOT}/coco_panoptic_eomt_large_640.bin"`,
`--epoch-num 80 --batch-size 12 --grad-accum-steps 3`, and
`--early-stop-patience 20` with four GPUs (effective batch size 36). Use
`--seed 0` in the public protocol; the historical released ViT-L checkpoint
records seed 45 in its metadata.

## 9. Metric depth

### 9.1 DSEC depth

```bash
python depth_anything_v2/metric_depth/train_dsec_HperRED.py \
  --experiment-id dsec_depth_vitb \
  --save-path "${HPERRED_OUTPUT_ROOT}/depth/dsec_depth_vitb" \
  --train-file splits/dsec_depth_train.txt.gz \
  --test-file splits/dsec_depth_validation.txt.gz \
  --arch vitb16 \
  --event-weight "${VITB_EVENT}" \
  --head-weight "${HPERRED_PRETRAINED_ROOT}/depth_anything_v2_metric_vkitti_vitb.pth" \
  --protocol full \
  --epochs 170 \
  --batch-size 12 \
  --encoder-lr 1e-6 \
  --decoder-lr 2e-6 \
  --weight-decay 1e-4 \
  --scheduler-gamma 0.9 \
  --scheduler-epoch 5 \
  --disparity-scale 0.00390625 \
  --width 640 \
  --height 480 \
  --seed 0 \
  --auto-resume
```

For a seed-0 reproduction of the released ViT-L configuration, use
`--arch vitl16 --event-weight "${VITL_EVENT}" --no-head-weight`,
`--epochs 60 --batch-size 4 --amp --amp-dtype fp16`,
`--encoder-lr 1.6e-6 --decoder-lr 1e-5 --weight-decay 8e-4`,
`--scheduler-gamma 0.985 --scheduler-epoch 1`, `--rmse-loss-weight 0.1`,
`--l1-loss-weight 0.05 --early-stop-patience 20`, and `--seed 0`.
The supplied historical ViT-L checkpoint records seed 45; strict loading and
inference are independent of that metadata value.

### 9.2 MVSEC depth

```bash
python depth_anything_v2/metric_depth/train_mvsec_HperRED.py \
  --experiment-id mvsec_depth_vitb \
  --save-path "${HPERRED_OUTPUT_ROOT}/depth/mvsec_depth_vitb" \
  --train-file splits/mvsec_depth_train.txt.gz \
  --test-file splits/mvsec_depth_test.txt.gz \
  --arch vitb16 \
  --event-weight "${VITB_EVENT}" \
  --head-weight "${HPERRED_PRETRAINED_ROOT}/depth_anything_v2_metric_vkitti_vitb.pth" \
  --protocol full \
  --epochs 120 \
  --batch-size 40 \
  --encoder-lr 2e-6 \
  --decoder-lr 4e-6 \
  --weight-decay 1e-4 \
  --scheduler-gamma 0.9 \
  --scheduler-epoch 5 \
  --depth-scale 0.01 \
  --width 346 \
  --height 260 \
  --seed 0 \
  --auto-resume
```

Both depth entrypoints evaluate the complete test split during training and save
`best.pth`, `best_model_only.pth`, `latest.pth`, and `train.log`.
For the released MVSEC ViT-L configuration, use
`--arch vitl16 --event-weight "${VITL_EVENT}"`, the ViT-L metric head,
`--epochs 60 --batch-size 32 --encoder-lr 1e-6 --decoder-lr 2e-6`,
`--weight-decay 5e-4 --scheduler-gamma 0.9 --scheduler-epoch 1`,
`--rmse-loss-weight 0.2 --l1-loss-weight 0.05 --early-stop-patience 4`,
and `--seed 0`.

## 10. N-Caltech101 classification

Classification is intentionally limited to the released N-Caltech101 full
fine-tuning protocol. It uses the normalized CLS token followed by a two-layer
MLP head, no training augmentation, and the complete `train + val` split.

### 10.1 Training

The following command reproduces the main ViT-B run:

```bash
python HperRED/downstream/transfer_ncaltech101_cls.py \
  --experiment-id ncaltech101_vitb \
  --output-root "${HPERRED_OUTPUT_ROOT}/cls/n-caltech101" \
  --data-root "${HPERRED_DOWNSTREAM_DATA_ROOT}/n-caltech101-cls" \
  --train-splits train val \
  --eval-split test \
  --exclude-classes background_google \
  --mean 0.07345665057179958 0.044384568266469575 0.07111679748300691 \
  --std 0.1123363415472064 0.0871208312838255 0.1125534886378027 \
  --arch vitb16 \
  --event-weight "${VITB_EVENT}" \
  --head-hidden-ratio 1.0 \
  --epochs 120 \
  --batch-size 40 \
  --encoder-lr 2e-5 \
  --head-lr 1.5e-4 \
  --weight-decay 8.75e-5 \
  --scheduler-gamma 0.95 \
  --scheduler-epoch 5 \
  --amp-dtype bf16 \
  --validate-on-start \
  --auto-resume \
  --seed 0
```

For ViT-S, use `--arch vits16 --event-weight "${VITS_EVENT}"`,
`--encoder-lr 1.5e-5`, and `--head-lr 2e-4`. For ViT-L, use
`--arch vitl16 --event-weight "${VITL_EVENT}"`; the ViT-B learning rates above
remain unchanged.

The trainer writes `config.json`, `train.log`, `checkpoints/latest.pth`, and
`checkpoints/best.pth`. `--auto-resume` restores model, optimizer, scaler,
training step, and best accuracy from `latest.pth`.

### 10.2 Released checkpoint evaluation

Evaluate the released N-Caltech101 ViT-B checkpoint with strict model loading:

```bash
python HperRED/downstream/transfer_ncaltech101_cls.py \
  --eval-only \
  --eval-checkpoint "${HPERRED_VFM_BEST_ROOT}/cls/n-caltech101/best_vitb/checkpoints/best.pth" \
  --experiment-id eval_ncaltech101_vitb \
  --output-root "${HPERRED_OUTPUT_ROOT}/cls/eval" \
  --data-root "${HPERRED_DOWNSTREAM_DATA_ROOT}/n-caltech101-cls" \
  --eval-split test \
  --exclude-classes background_google \
  --mean 0.07345665057179958 0.044384568266469575 0.07111679748300691 \
  --std 0.1123363415472064 0.0871208312838255 0.1125534886378027 \
  --arch vitb16 \
  --event-weight "${VITB_EVENT}" \
  --batch-size 40 \
  --amp-dtype bf16 \
  --seed 0
```

The architecture and MLP dimensions are read from the released checkpoint, while
`--event-weight` deliberately comes from the portable path supplied on the command
line. This avoids reusing workstation-specific paths stored in historical checkpoint
metadata.

## 11. Qualitative visualization

The visualization entrypoint uses the stable `best_vitl` aliases under
`HPERRED_VFM_BEST_ROOT`. Segmentation and depth save `gt`, `event`, `rgb`, and
`pred` separately. Classification saves the event image plus `gt` and `pred`
label cards; it does not fabricate a paired RGB frame. Event backgrounds are
converted from black to white. Depth uses a sparse, no-hole-filling Turbo
colormap; invalid pixels remain white. Missing required RGB frames and invalid
colormap names are treated as errors instead of producing a placeholder or
silently changing the colormap. For the sparse local MVSEC RGB export, the
nearest available frame is allowed and recorded as `nearest` in the
visualization manifest.

```bash
python HperRED/visualization/visualize_vfm_best.py \
  --device cuda:0 \
  --tasks segmentation depth classification \
  --datasets dsec_seg ddd17_seg dsec_depth mvsec_depth ncaltech101_cls \
  --top-k 5 \
  --output-root "${HPERRED_VFM_BEST_ROOT}/visualizations"
```

Use `--max-samples N` for a quick pipeline check before scanning the complete
datasets.

## 12. Reproducibility notes

- All main protocols use the complete training split. There is no few-shot branch.
- `train_repeat_factor` only repeats the complete selected training dataset.
- DSEC/DDD17 segmentation batch size is global across distributed ranks.
- Every training/evaluation command uses base seed `0`. Distributed jobs derive
  each process seed as `base_seed + global_rank`; all samplers share base seed `0`,
  and DataLoader workers derive deterministic seeds from their process generator.
- Historical released checkpoints retain the random seed used by their original
  run in checkpoint metadata. The public training entrypoints now default to seed
  `0`; this does not alter strict inference loading of those released weights.
- Depth and N-Caltech101 scripts record the complete parsed configuration in
  `train.log` and in each full checkpoint.
- Use `--resume` or `--auto-resume` only with the complete `latest.pth` or
  `last.pth` emitted by the corresponding trainer. Model, optimizer, scheduler,
  progress, and best-metric fields are required; missing state is not inferred
  from sibling files. Model-only checkpoints are for strict inference or
  initialization loading.
- Set a unique torchrun port for concurrent distributed jobs.
- Released segmentation, depth, and N-Caltech101 checkpoints are loaded with
  `strict=True`; architecture names and tensor keys must match.
- The released ViT-S/ViT-B depth checkpoints store a bare DAv2 state, while
  ViT-L stores the calibration wrapper state. Both documented layouts are
  accepted, but every base-model key and tensor shape must match exactly.

## 13. Acknowledgments

This implementation includes minimal runtime subsets adapted from
[DINOv3](https://github.com/facebookresearch/dinov3),
[EoMT](https://github.com/tue-mps/eomt), and
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2).
Their copyright headers and upstream license files are retained. Please cite the
corresponding upstream works and datasets when using this code.
