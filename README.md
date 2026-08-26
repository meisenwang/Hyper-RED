# Hper-RED

Official anonymous implementation of Hper-RED for dense event-stream representation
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

## 3. Public pretrained weights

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

## 4. Data preparation

### 4.1 Pretraining pairs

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

### 4.2 DSEC segmentation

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

### 4.3 DDD17 segmentation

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

### 4.4 DSEC depth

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

### 4.5 MVSEC depth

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

### 4.6 N-Caltech101 classification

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


## 5. Event encoder pretraining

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

## 6. Semantic segmentation

### 6.1 DSEC full fine-tuning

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

### 6.2 DDD17 full fine-tuning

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

## 7. Metric depth

### 7.1 DSEC depth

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

### 7.2 MVSEC depth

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

## 8. N-Caltech101 classification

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

## 9. Acknowledgments

This implementation includes minimal runtime subsets adapted from
[DINOv3](https://github.com/facebookresearch/dinov3),
[EoMT](https://github.com/tue-mps/eomt), and
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2).
Their copyright headers and upstream license files are retained. Please cite the
corresponding upstream works and datasets when using this code.
