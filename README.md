<div align="center">
  <h2 align="center"><strong>Hyper-RED: Scalable Event Pre-training via Semantic Hypergraph Distillation</strong></h2>
  <p align="center">
    <a>Meisen Wang</a><sup>1</sup>&nbsp;&nbsp;
    <a>Zhiqiang Tian</a><sup>1</sup>&nbsp;&nbsp;
    <a>Wei Bao</a><sup>2</sup>&nbsp;&nbsp;
    <a>Chengjie Wang</a><sup>3</sup>&nbsp;&nbsp;
    <a>Shaoyi Du</a><sup>1</sup>&nbsp;&nbsp;
    <a>Siqi Li</a><sup>2</sup>
    <br>
    <sub><em>
      <sup>1</sup>Xi'an Jiaotong University&nbsp;&nbsp;&nbsp;
      <sup>2</sup>Tsinghua University&nbsp;&nbsp;&nbsp;
      <sup>3</sup>Inner Mongolia Agricultural University
    </em></sub>
  </p>
</div>

<p align="center">
  <img src="https://img.shields.io/badge/AAAI%202027-Paper-blueviolet" alt="AAAI 2027 Paper (coming soon)" title="AAAI paper link coming soon">
  <a href="https://arxiv.org/pdf/2609.16811"><img src="https://img.shields.io/badge/Preprint-PDF-blue" alt="Preprint PDF"></a>
  <a href="https://huggingface.co/mswang967/Hyper-RED"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Hugging%20Face-yellow" alt="Model Weights"></a>
  <a href="mailto:3125158005@stu.xjtu.edu.cn"><img src="https://img.shields.io/badge/Contact-Email-green" alt="Contact Email"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-orange" alt="Apache 2.0 License"></a>
</p>

## 🔥 News
[2026.12.1]  🎉 Our paper has been accepted to AAAI 2027!

[2026.12.2]  💻 The official implementation of **Hyper-RED** is now available in this repository. 

[2026.12.10] 🤗 The pretrained **Hyper-RED** model weights are now available on [Hugging Face](https://huggingface.co/mswang967/Hyper-RED/tree/main).

## 🔍 Overview
Hyper-RED is a scalable image-to-event pre-training framework that bridges the image–event modality gap via semantic hypergraph distillation from frozen DINOv3 teachers. By aligning high-order intra- and cross-modal token relations rather than rigid one-to-one correspondences, Hyper-RED scales from ViT-S to ViT-L, and achieves state-of-the-art overall performance across object recognition, semantic segmentation, and monocular depth estimation.

<p align="center">
  <img src="assets/radar.png" alt="Illustration of performance" width="85%">
</p>

## 📊 Main Results

### Overview across Three Tasks & Five Benchmarks

<div align="center">

| Model | Backbone | N-Caltech101<br>(Acc1 ↑ / Acc5 ↑) | DDD17-Seg<br>(Acc ↑ / mIoU ↑) | DSEC-Seg<br>(Acc ↑ / mIoU ↑) | MVSEC-Depth<br>(δ₁ ↑ / RMSE ↓) | DSEC-Depth<br>(δ₁ ↑ / RMSE ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hyper-RED** | ViT-S/16 | 94.81 / 98.83 | 91.58 / 62.55 | 91.83 / 61.43 | 0.776 / 3.596 | 0.838 / 4.513 |
| **Hyper-RED** | ViT-B/16 | <u>97.62</u> / <u>99.68</u> | 92.54 / <u>65.58</u> | <u>93.14</u> / 65.35 | <u>0.804</u> / <u>3.449</u> | 0.864 / 4.193 |
| **Hyper-RED** | ViT-L/16 | **98.25** / **99.89** | 93.08 / **67.16** | **93.86** / <u>69.04</u> | **0.807** / **3.383** | **0.904** / **3.624** |

</div>

<!-- ==================== Table 1: Monocular Depth Estimation ==================== -->
<details>
<summary><b>🏔️ Monocular Depth Estimation — MVSEC-Depth & DSEC-Depth (Click to expand)</b></summary>
<br>

<div align="center">
<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th rowspan="2" align="center">Venue</th>
      <th rowspan="2" align="center">Backbone</th>
      <th colspan="6" align="center">MVSEC-Depth</th>
      <th colspan="6" align="center">DSEC-Depth</th>
    </tr>
    <tr>
      <th align="center">δ<sub>1</sub> ↑</th>
      <th align="center">δ<sub>2</sub> ↑</th>
      <th align="center">δ<sub>3</sub> ↑</th>
      <th align="center">AbsRel ↓</th>
      <th align="center">RMSE ↓</th>
      <th align="center">RMSE<sub>log</sub> ↓</th>
      <th align="center">δ<sub>1</sub> ↑</th>
      <th align="center">δ<sub>2</sub> ↑</th>
      <th align="center">δ<sub>3</sub> ↑</th>
      <th align="center">AbsRel ↓</th>
      <th align="center">RMSE ↓</th>
      <th align="center">RMSE<sub>log</sub> ↓</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="15" align="left"><i>RGB Initialization<sup>†</sup></i></td></tr>
    <tr>
      <td>E2Depth</td><td align="center">3DV'20</td><td align="center">ResNet-18</td>
      <td align="center">0.432</td><td align="center">0.717</td><td align="center">0.868</td><td align="center">0.420</td><td align="center">7.268</td><td align="center">0.455</td>
      <td align="center">0.409</td><td align="center">0.719</td><td align="center">0.891</td><td align="center">0.395</td><td align="center">13.258</td><td align="center">0.412</td>
    </tr>
    <tr>
      <td>EReFormer</td><td align="center">TCSVT'24</td><td align="center">Swin-T</td>
      <td align="center">0.391</td><td align="center">0.652</td><td align="center">0.810</td><td align="center">0.551</td><td align="center">8.373</td><td align="center">0.523</td>
      <td align="center">0.524</td><td align="center">0.824</td><td align="center">0.945</td><td align="center">0.297</td><td align="center">11.608</td><td align="center">0.334</td>
    </tr>
    <tr><td colspan="15" align="left"><i>Event Pretraining<sup>†</sup></i></td></tr>
    <tr>
      <td>ECDP</td><td align="center">ICCV'23</td><td align="center">ViT-S/16</td>
      <td align="center">0.476</td><td align="center">0.772</td><td align="center">0.863</td><td align="center">0.496</td><td align="center">7.680</td><td align="center">0.506</td>
      <td align="center">0.528</td><td align="center">0.818</td><td align="center">0.938</td><td align="center">0.324</td><td align="center">11.473</td><td align="center">0.376</td>
    </tr>
    <tr>
      <td>ECDDP</td><td align="center">ECCV'24</td><td align="center">ViT-S/16</td>
      <td align="center">0.513</td><td align="center">0.762</td><td align="center">0.871</td><td align="center">0.428</td><td align="center">6.957</td><td align="center">0.469</td>
      <td align="center">0.545</td><td align="center">0.857</td><td align="center">0.959</td><td align="center">0.263</td><td align="center">9.477</td><td align="center">0.294</td>
    </tr>
    <tr>
      <td>DepthAnyEvent-R</td><td align="center">ICCV'25</td><td align="center">ViT-S/16</td>
      <td align="center">0.489</td><td align="center">0.751</td><td align="center">0.878</td><td align="center">0.365</td><td align="center">6.465</td><td align="center">0.483</td>
      <td align="center">0.691</td><td align="center">0.930</td><td align="center">0.981</td><td align="center">0.191</td><td align="center">8.880</td><td align="center">0.266</td>
    </tr>
    <tr>
      <td>ScaleEvent</td><td align="center">CVPR'26</td><td align="center">ViT-L/16</td>
      <td align="center">0.625</td><td align="center">0.834</td><td align="center">0.934</td><td align="center">0.268</td><td align="center">5.554</td><td align="center">0.343</td>
      <td align="center"><u>0.896</u></td><td align="center"><u>0.983</u></td><td align="center"><u>0.997</u></td><td align="center"><u>0.101</u></td><td align="center"><u>3.694</u></td><td align="center"><u>0.144</u></td>
    </tr>
    <tr>
      <td>Hyper-RED (Ours)</td><td align="center">–</td><td align="center">ViT-S/16</td>
      <td align="center">0.776</td><td align="center">0.940</td><td align="center">0.982</td><td align="center">0.165</td><td align="center">3.596</td><td align="center">0.214</td>
      <td align="center">0.838</td><td align="center">0.965</td><td align="center">0.992</td><td align="center">0.123</td><td align="center">4.513</td><td align="center">0.167</td>
    </tr>
    <tr>
      <td>Hyper-RED (Ours)</td><td align="center">–</td><td align="center">ViT-B/16</td>
      <td align="center"><u>0.804</u></td><td align="center"><u>0.943</u></td><td align="center"><u>0.982</u></td><td align="center"><u>0.155</u></td><td align="center"><u>3.449</u></td><td align="center"><u>0.205</u></td>
      <td align="center">0.864</td><td align="center">0.974</td><td align="center">0.995</td><td align="center">0.111</td><td align="center">4.193</td><td align="center">0.158</td>
    </tr>
    <tr>
      <td><b>Hyper-RED (Ours)</b></td><td align="center">–</td><td align="center">ViT-L/16</td>
      <td align="center"><b>0.807</b></td><td align="center"><b>0.947</b></td><td align="center"><b>0.983</b></td><td align="center"><b>0.152</b></td><td align="center"><b>3.383</b></td><td align="center"><b>0.202</b></td>
      <td align="center"><b>0.904</b></td><td align="center"><b>0.985</b></td><td align="center"><b>0.998</b></td><td align="center"><b>0.096</b></td><td align="center"><b>3.624</b></td><td align="center"><b>0.137</b></td>
    </tr>
  </tbody>
</table>
</div>
<p align="center"><sub><sup>†</sup> denotes fully supervised training.</sub></p>
</details>

<!-- ==================== Table 2: Object Recognition ==================== -->
<details>
<summary><b>🎯 Object Recognition — N-Caltech101 (Click to expand)</b></summary>
<br>

<div align="center">
<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th rowspan="2" align="center">Venue</th>
      <th rowspan="2" align="center">Backbone</th>
      <th colspan="2" align="center">N-Caltech101</th>
    </tr>
    <tr>
      <th align="center">acc1 ↑</th>
      <th align="center">acc5 ↑</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="5" align="left"><i>Training from scratch</i></td></tr>
    <tr><td>ViT</td><td align="center">ICLR'21</td><td align="center">ViT-S/16</td><td align="center">55.63</td><td align="center">–</td></tr>
    <tr><td colspan="5" align="left"><i>RGB Initialization<sup>†</sup></i></td></tr>
    <tr><td>BEiT</td><td align="center">ICLR'22</td><td align="center">ViT-B/16</td><td align="center">53.10</td><td align="center">–</td></tr>
    <tr><td>MAE</td><td align="center">CVPR'22</td><td align="center">ViT-B/16</td><td align="center">67.68</td><td align="center">–</td></tr>
    <tr><td>MoCo-v3</td><td align="center">ICCV'21</td><td align="center">ViT-S/16</td><td align="center">76.59</td><td align="center">–</td></tr>
    <tr><td>DINOv2</td><td align="center">TMLR'24</td><td align="center">ViT-S/16</td><td align="center">91.94</td><td align="center">98.12</td></tr>
    <tr><td colspan="5" align="left"><i>Event Representation Learning<sup>†</sup></i></td></tr>
    <tr><td>EventPillars</td><td align="center">AAAI'25</td><td align="center">ResNet-34</td><td align="center">85.30</td><td align="center">–</td></tr>
    <tr><td>EVA-L</td><td align="center">ICLR'26</td><td align="center">EVA-L</td><td align="center">86.30</td><td align="center">–</td></tr>
    <tr><td>OmniEvent</td><td align="center">AAAI'26</td><td align="center">ResNet-34</td><td align="center">90.20</td><td align="center">–</td></tr>
    <tr><td colspan="5" align="left"><i>Event Pretraining<sup>†</sup></i></td></tr>
    <tr><td>ECDP</td><td align="center">ICCV'23</td><td align="center">ViT-S/16</td><td align="center">87.66</td><td align="center">–</td></tr>
    <tr><td>EventBind</td><td align="center">ECCV'24</td><td align="center">ViT-B/16</td><td align="center">94.08</td><td align="center">–</td></tr>
    <tr><td>GEP</td><td align="center">CVPR'26</td><td align="center">ViT-B/16</td><td align="center">96.47</td><td align="center">99.56</td></tr>
    <tr><td>Hyper-RED (Ours)</td><td align="center">–</td><td align="center">ViT-S/16</td><td align="center">94.81</td><td align="center">98.83</td></tr>
    <tr><td>Hyper-RED (Ours)</td><td align="center">–</td><td align="center">ViT-B/16</td><td align="center"><u>97.62</u></td><td align="center"><u>99.68</u></td></tr>
    <tr><td><b>Hyper-RED (Ours)</b></td><td align="center">–</td><td align="center">ViT-L/16</td><td align="center"><b>98.25</b></td><td align="center"><b>99.89</b></td></tr>
  </tbody>
</table>
</div>
</details>

<!-- ==================== Table 4: Semantic Segmentation ==================== -->
<details>
<summary><b>🎨 Semantic Segmentation — DDD17-Seg & DSEC-Semantic (Click to expand)</b></summary>
<br>

<div align="center">
<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th rowspan="2" align="center">Venue</th>
      <th rowspan="2" align="center">Backbone</th>
      <th colspan="2" align="center">DDD17</th>
      <th colspan="2" align="center">DSEC</th>
    </tr>
    <tr>
      <th align="center">Acc ↑</th>
      <th align="center">mIoU ↑</th>
      <th align="center">Acc ↑</th>
      <th align="center">mIoU ↑</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="7" align="left"><i>RGB Initialization<sup>†</sup></i></td></tr>
    <tr><td>Ev-SegNet</td><td align="center">CVPRW'19</td><td align="center">Xception</td><td align="center">89.76</td><td align="center">54.81</td><td align="center">88.61</td><td align="center">51.76</td></tr>
    <tr><td>E2VID</td><td align="center">TPAMI'19</td><td align="center">ResNet-18</td><td align="center">85.84</td><td align="center">48.47</td><td align="center">80.06</td><td align="center">44.08</td></tr>
    <tr><td>PVT-FPN</td><td align="center">ICCV'21</td><td align="center">ResNet-34</td><td align="center"><u>94.28</u></td><td align="center">53.89</td><td align="center">–</td><td align="center">–</td></tr>
    <tr><td>MaskCLIP</td><td align="center">ECCV'22</td><td align="center">ViT-B/16</td><td align="center">90.50</td><td align="center">61.27</td><td align="center">89.81</td><td align="center">55.01</td></tr>
    <tr><td>ESS</td><td align="center">ECCV'22</td><td align="center">E2VID</td><td align="center">88.43</td><td align="center">53.09</td><td align="center">84.17</td><td align="center">45.38</td></tr>
    <tr><td>ESS-Sup</td><td align="center">ECCV'22</td><td align="center">E2VID</td><td align="center">91.08</td><td align="center">61.37</td><td align="center">89.37</td><td align="center">53.29</td></tr>
    <tr><td>HMNet</td><td align="center">CVPR'23</td><td align="center">HMNet-L1</td><td align="center">–</td><td align="center">–</td><td align="center">89.80</td><td align="center">55.00</td></tr>
    <tr><td>EvSegformer</td><td align="center">TIP'23</td><td align="center">MiT-B1</td><td align="center"><b>94.72</b></td><td align="center">54.41</td><td align="center">–</td><td align="center">–</td></tr>
    <tr><td>FC-CLIP</td><td align="center">NeurIPS'23</td><td align="center">CNeXt-L</td><td align="center">90.68</td><td align="center">62.01</td><td align="center">89.97</td><td align="center">55.67</td></tr>
    <tr><td>DINOv2</td><td align="center">TMLR'24</td><td align="center">ViT-S/16</td><td align="center">–</td><td align="center">53.85</td><td align="center">–</td><td align="center">52.17</td></tr>
    <tr><td>HALSIE</td><td align="center">WACV'24</td><td align="center">SNN-ANN</td><td align="center">92.50</td><td align="center">60.66</td><td align="center">89.01</td><td align="center">52.43</td></tr>
    <tr><td>ESEG</td><td align="center">AAAI'25</td><td align="center">MiT-B1</td><td align="center">90.68</td><td align="center">59.97</td><td align="center">91.47</td><td align="center">57.55</td></tr>
    <tr><td>KWYAF</td><td align="center">AAAI'25</td><td align="center">MiT-B0</td><td align="center">91.32</td><td align="center">62.41</td><td align="center">90.87</td><td align="center">57.75</td></tr>
    <tr><td colspan="7" align="left"><i>Event Pretraining<sup>†</sup></i></td></tr>
    <tr><td>ECDP</td><td align="center">ICCV'23</td><td align="center">ResNet-50</td><td align="center">–</td><td align="center">59.15</td><td align="center">–</td><td align="center">59.16</td></tr>
    <tr><td>ECDDP</td><td align="center">ECCV'24</td><td align="center">ViT-S/16</td><td align="center">–</td><td align="center">55.73</td><td align="center">–</td><td align="center">56.38</td></tr>
    <tr><td>ECDDP</td><td align="center">ECCV'24</td><td align="center">Swin-T/7</td><td align="center">–</td><td align="center">62.56</td><td align="center">–</td><td align="center">61.25</td></tr>
    <tr><td>OpenESS</td><td align="center">CVPR'24</td><td align="center">ResNet-50</td><td align="center">–</td><td align="center">57.01</td><td align="center">–</td><td align="center">55.01</td></tr>
    <tr><td>OpenESS</td><td align="center">CVPR'24</td><td align="center">E2VID</td><td align="center">91.05</td><td align="center">63.00</td><td align="center">90.21</td><td align="center">57.21</td></tr>
    <tr><td>STP</td><td align="center">ICCV'25</td><td align="center">ResNet-50</td><td align="center">–</td><td align="center">62.13</td><td align="center">–</td><td align="center">61.29</td></tr>
    <tr><td>STP</td><td align="center">ICCV'25</td><td align="center">Swin-T/7</td><td align="center">–</td><td align="center">63.29</td><td align="center">–</td><td align="center">62.05</td></tr>
    <tr><td>GEP</td><td align="center">CVPR'26</td><td align="center">ViT-B/16</td><td align="center">–</td><td align="center">61.90</td><td align="center">–</td><td align="center">67.37</td></tr>
    <tr><td>ScaleEvent</td><td align="center">CVPR'26</td><td align="center">ViT-L/16</td><td align="center">92.62</td><td align="center">65.08</td><td align="center">93.10</td><td align="center"><b>69.65</b></td></tr>
    <tr><td>Hyper-RED (Ours)</td><td align="center">–</td><td align="center">ViT-S/16</td><td align="center">91.58</td><td align="center">62.55</td><td align="center">91.83</td><td align="center">61.43</td></tr>
    <tr><td>Hyper-RED (Ours)</td><td align="center">–</td><td align="center">ViT-B/16</td><td align="center">92.54</td><td align="center"><u>65.58</u></td><td align="center"><u>93.14</u></td><td align="center">65.35</td></tr>
    <tr><td><b>Hyper-RED (Ours)</b></td><td align="center">–</td><td align="center">ViT-L/16</td><td align="center">93.08</td><td align="center"><b>67.16</b></td><td align="center"><b>93.86</b></td><td align="center"><u>69.04</u></td></tr>
  </tbody>
</table>
</div>
<p align="center"><sub>All metrics are reported in percentage (%).</sub></p>
</details>

## 🚀 Quick Start

The examples use ViT-S/16 (`vits16`). To use ViT-B/16 or ViT-L/16, set `--arch` to `vitb16` or `vitl16` and use checkpoints of the same size.

### 1. Environment Setup

Create a Python 3.10 environment and install the CUDA 12.6 build of PyTorch.

```bash
conda create -n hyper-red python=3.10 -y
conda activate hyper-red
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

### 2. Data Preparation

#### (1) Pretraining

Pass the dataset ID and its raw directory to the [pretraining converter](tools/preprocess/pretrain/__main__.py) using `--source`. The dataset IDs below select the corresponding scripts.

- [COESOT](https://pan.baidu.com/s/12XDlKABlz3lDkJJEDvsu9A) ([pretrain/aedat_frames.py](tools/preprocess/pretrain/aedat_frames.py))  
  **Expected structure** `{training_subset,testing_subset}/<seq>/` containing `<seq>.aedat4` and `<seq>_aps/`. The download code is `AHUT`.
- [DAVIS17_existing_events](https://drive.google.com/file/d/1ydDTgAbiP18IU7jVU1JvFeJjJfQux4Df/view) ([pretrain/frame_files.py](tools/preprocess/pretrain/frame_files.py))  
  **Expected structure** `<seq>/event_ori/*.npy` and `<seq>/rgb_image/*.bmp` with matching filenames before the extension.
- [DDD17](https://pkuml.org/resources/pku-ddd17-car.html) ([pretrain/frame_files.py](tools/preprocess/pretrain/frame_files.py))  
  **Expected structure** PKU-DDD17-CAR recording lists `rec*.txt`, images in `aps_images/<recording>/` and events in `dvs_events/<recording>/`.
- [DSEC](https://dsec.ifi.uzh.ch/dsec-datasets/download/) ([pretrain/dsec.py](tools/preprocess/pretrain/dsec.py))  
  **Expected structure** Pass `train/` as the source. Each sequence contains `events/left/events.h5`, `images/timestamps.txt` and [remapped RGB frames](https://dsec.ifi.uzh.ch/dsec-detection/) in `images/left/distorted/`.
- [FEVD](https://sites.google.com/view/fevd-cvpr2024) ([pretrain/fevd.py](tools/preprocess/pretrain/fevd.py))  
  **Expected structure** `<scene>/warped_events/*.npz` and `<scene>/gt_down_corrected/*.png`.
- [HighREV](https://codalab.lisn.upsaclay.fr/my/datasets/download/9f275580-9b38-4984-b995-1e59e96b6111) ([pretrain/frame_files.py](tools/preprocess/pretrain/frame_files.py))  
  **Expected structure** `{train,val}/sharp/*.png` and 11 matching NPZ segments per frame in `{train,val}/event/`.
- [MVSEC](https://daniilidis-group.github.io/mvsec/download/) ([pretrain/mvsec.py](tools/preprocess/pretrain/mvsec.py))  
  **Expected structure** `<scene>/<seq>_data.hdf5` containing left DAVIS events and frames.
- [SEE-600K](https://huggingface.co/datasets/yunfanlu/SEE-600K/tree/main/RoboticArm) ([pretrain/see600k.py](tools/preprocess/pretrain/see600k.py))  
  **Expected structure** Under `RoboticArm/`, each `<scene>/<recording>/frame_event/` contains timestamped PNG frames and NPY events.
- [VisEvent](https://www.dropbox.com/scl/fo/r406wsgll56fy0hhhwu62/AFo3cjXjSI4Dzjn5nlnXNW0?rlkey=ecgyd26j1ycfl1jbm4pwc3vbn&st=rzf95buf&dl=0) ([pretrain/aedat_frames.py](tools/preprocess/pretrain/aedat_frames.py))  
  **Expected structure** `{train_subset,test_subset}/<seq>/` containing an AEDAT4 recording and `vis_imgs/`.
- [Cityscapes_v2e_noslomo](https://www.cityscapes-dataset.com/downloads/) ([synthetic.py](tools/preprocess/synthetic.py))  
  **Expected structure** `leftImg8bit_sequence/<split>/<city>/` and `timestamp_sequence/<split>/<city>/` with matching frame and timestamp files.
- [DECD_v2e_noslomo](https://rpg.ifi.uzh.ch/event_driving_datasets.html) ([synthetic.py](tools/preprocess/synthetic.py))  
  **Expected structure** Place the reference MP4 videos directly in the source directory.
- [DSEC_v2e_noslomo and DSEC_v2e_slomo](https://dsec.ifi.uzh.ch/dsec-detection/) ([synthetic.py](tools/preprocess/synthetic.py))  
  **Expected structure** Place the remapped RGB frames in `{train,test}/<seq>_<frame>.png`.
- [GoPro_v2e_noslomo](https://huggingface.co/datasets/snah/GOPRO_Large/resolve/main/GOPRO_Large_all.zip) ([synthetic.py](tools/preprocess/synthetic.py))  
  **Expected structure** `<split>/<seq>/` containing the 240 fps sharp frames from `GOPRO_Large_all`.
- [KITTI_image02_v2e_noslomo](https://www.cvlibs.net/datasets/kitti/raw_data.php) ([synthetic.py](tools/preprocess/synthetic.py))  
  **Expected structure** `<date>/<drive>_sync/image_02/` containing `data/*.png` and `timestamps.txt`.

```bash
python -m tools.preprocess.pretrain DSEC --source /path/to/DSEC/train
python -m tools.preprocess.pretrain GoPro_v2e_noslomo --source /path/to/GoPro \
    --v2e-dir /path/to/v2e --v2e-python /path/to/v2e-env/bin/python
```

#### (2) Downstream tasks

The paths below are relative to `data/downstream/`. Set `HPERRED_DOWNSTREAM_DATA_ROOT` to use another directory.

- [Paired N-Caltech101](https://download.ifi.uzh.ch/rpg/web/data/VID2E/Paired_N-Caltech101.zip) ([classification/ncaltech101.py](tools/preprocess/classification/ncaltech101.py))  
  **Expected structure** Under `n-caltech101/Paired_N-Caltech101/`, keep `N-Caltech101/<class>/cam0_events_*.npy` and the `train.txt`, `val.txt` and `test.txt` lists in `split_train_0.5_val_0.25_test_0.25_new/`.
- [DDD17-Seg](https://download.ifi.uzh.ch/rpg/ESS/ddd17_seg.tar.gz) ([segmentation/ddd17.py](tools/preprocess/segmentation/ddd17.py))  
  **Expected structure** Each `ddd17-seg/ddd17_seg/data/<scene>/` contains `events.dat.t`, `events.dat.xyp`, `index/index_50ms.npy` and `segmentation_masks/*.png`.
- [DSEC-Semantic](https://dsec.ifi.uzh.ch/dsec-semantic/) ([segmentation/dsec.py](tools/preprocess/segmentation/dsec.py))  
  **Expected structure** Under `dsec-seg/`, place events in `<split>/<seq>/events/left/events.h5` and the `11classes/` masks and `<seq>_semantic_timestamps.txt` in `labels/<split>/<seq>/`.
- [DSEC-Depth](https://dsec.ifi.uzh.ch/dsec-datasets/download/) ([depth/dsec.py](tools/preprocess/depth/dsec.py))  
  **Expected structure** Place `events.h5` and `rectify_map.h5` in `dsec-seg/train/<seq>/events/left/`. Under `dsec-depth/<seq>/`, keep `disparity/event/*.png`, `disparity/timestamps.txt` and `calibration/cam_to_cam.yaml`.
- [MVSEC-Depth](https://daniilidis-group.github.io/mvsec/download/) ([depth/mvsec.py](tools/preprocess/depth/mvsec.py))  
  **Expected structure** Place `<seq>_data.bag` and `<seq>_gt.bag` in `mvsec-ori/<split>/<seq>/`. Use `train` for `outdoor_day2` and `test` for `outdoor_day1` and `outdoor_night1` through `outdoor_night3`.

```bash
conda run -n hyper-red-ncal python -m tools.preprocess.classification.ncaltech101
python -m tools.preprocess.segmentation.ddd17
python -m tools.preprocess.segmentation.dsec
python -m tools.preprocess.depth.dsec
python -m tools.preprocess.depth.mvsec
```

### 3. Pretraining

Train on four GPUs with the prepared image–event pairs in `data/pretrain-processed/`.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python HperRED/pretrain/pretrain_ddp.py --arch vits16
```

### 4. Downstream Tasks

#### (1) Object Classification

```bash
python HperRED/downstream/transfer_ncaltech101_cls.py --arch vits16

python HperRED/downstream/transfer_ncaltech101_cls.py --arch vits16 --eval-only
```

#### (2) Semantic Segmentation

```bash
# DSEC-Semantic
python HperRED/downstream/transfer_dsec_eomt.py --arch vits16

# DDD17
python HperRED/downstream/transfer_ddd17_eomt.py --arch vits16
```

#### (3) Depth Estimation

```bash
# DSEC-Depth
python depth_anything_v2/metric_depth/train_dsec_HperRED.py --arch vits16

# MVSEC
python depth_anything_v2/metric_depth/train_mvsec_HperRED.py --arch vits16
```

## 👍 Acknowledgments
Thanks to [ScaleEvent](https://github.com/zhiwen-xdu/ScaleEvent/tree/main), [Ev-Waymo](https://github.com/mickeykang16/Ev3DOD?tab=readme-ov-file) VID2E dataset, [VID2E](https://github.com/uzh-rpg/rpg_vid2e), [DINOv3](https://github.com/facebookresearch/dinov3), [EOMT](https://github.com/tue-mps/eomt), [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2), [SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT) projects.


## 🏷️ Citation

If this project is useful for your research, please cite:

```bibtex
@inproceedings{wang2027hyper,
  title     = {{Hyper-RED}: Scalable Event Pre-training via Semantic Hypergraph Distillation},
  author    = {Wang, Meisen and Tian, Zhiqiang and Bao, Wei and
               Wang, Chengjie and Du, Shaoyi and Li, Siqi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 📄 License

This project is released under the Apache 2.0 License. Third-party components and pretrained weights (e.g., DINOv3, EoMT, Depth-Anything-V2, and SEA-RAFT) remain subject to their respective licenses.
