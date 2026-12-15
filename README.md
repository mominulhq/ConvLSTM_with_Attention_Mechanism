# ConvLSTM with Attention Mechanisms

**Code accompanying the paper "Physiotherapy Exercise Classification by Exploring Knowledge Distillation with Attention Modules" (IEEE NCIM 2023)**

[![Paper](https://img.shields.io/badge/IEEE-NCIM%202023-00629B?logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/abstract/document/10212747)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FNCIM59001.2023.10212747-blue)](https://doi.org/10.1109/NCIM59001.2023.10212747)
[![Framework](https://img.shields.io/badge/Keras%20%2F%20TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://keras.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A Keras implementation of a **Convolutional LSTM (ConvLSTM)** video classifier with three attention modules: **Squeeze-and-Excitation**, **Channel Attention** and **Spatial Attention**. It classifies spatio-temporal data such as physiotherapy exercise videos.

---

## Associated paper

> **Physiotherapy Exercise Classification by Exploring Knowledge Distillation with Attention Modules**
> Manik Hossain, Sumaiya Binte Siraj, Md. Mominul Haque, Gihun Song, Byungyong Ryu, Md. Tauhid Bin Iqbal
> *2023 International Conference on Next-Generation Computing, IoT and Machine Learning (NCIM)*, Gazipur, Bangladesh, June 16–17, 2023.
> [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/10212747) · DOI: [10.1109/NCIM59001.2023.10212747](https://doi.org/10.1109/NCIM59001.2023.10212747)

AI-based physiotherapy assistants need a model that classifies exercise videos accurately and is light enough to run in real time. The paper studies **knowledge distillation**, both online and self-distillation, to compress **ConvLSTM** and **LRCN** (Long-term Recurrent Convolutional Network) classifiers. It combines them with several **attention modules**, then compares architectural combinations and hyperparameters, and recommends the best-performing configurations for assistive systems.

This repository provides the **ConvLSTM + attention** model definitions explored in that study.

## Model

```
Video clip (T × H × W × 3)
  └─► ConvLSTM2D(4)  ─► MaxPool3D(1,2,2) ─► Dropout
  └─► ConvLSTM2D(32) ─► MaxPool3D(1,2,2) ─► Dropout
  └─► ConvLSTM2D(64) ─► MaxPool3D(1,2,2) ─► Dropout
        ├─► Squeeze-and-Excitation block ─┐
        ├─► Spatial attention block       ├─► Concatenate
        └─► Channel attention block      ─┘
  └─► ConvLSTM2D(128) ─► MaxPool3D(1,2,2) ─► Flatten ─► Dense (softmax)
```

### Attention modules

| Module | Function | What it does |
|---|---|---|
| **Squeeze-and-Excitation (SE)** | `squeeze_excite_block` | Global average pooling and a bottleneck MLP produce channel weights, which gate a 1 × 1 convolutional attention map ([Hu *et al.*, 2018](https://arxiv.org/abs/1709.01507)). |
| **Channel attention** | `channel_attention` | A shared MLP over global average- and max-pooled descriptors re-weights each feature channel (CBAM-style, [Woo *et al.*, 2018](https://arxiv.org/abs/1807.06521)). |
| **Spatial attention** | `spatial_attention_block` | Channel-wise mean and max maps go through a 7 × 7 ConvLSTM gate, highlighting informative regions across frames. |

The three attention outputs are concatenated by default. To test a single module, uncomment `x = x1`, `x = x2` or `x = x3` in `create_convlstm_model_functional()`.

### Model builders

| Function | Description |
|---|---|
| `create_convlstm_model()` | Baseline: four stacked ConvLSTM2D layers (4 → 8 → 14 → 16 filters), no attention |
| `create_convlstm_model_functional()` | ConvLSTM with SE, channel and spatial attention (the diagram above) |

## Repository structure

```
ConvLSTM_with_Attention_Mechanism/
├── Model          # Keras source: attention blocks and ConvLSTM model builders
├── CITATION.cff   # Citation metadata (GitHub "Cite this repository")
├── LICENSE        # MIT
└── README.md
```

## Getting started

### Requirements

- Python 3.8+
- TensorFlow 2.x (includes Keras)

```bash
pip install tensorflow
```

### Usage

`Model` is a Python source file. Save it as `model.py` (or copy its contents into your training script). Then define the input and label configuration that the builders expect:

```python
SEQUENCE_LENGTH = 20                 # frames per clip
IMAGE_HEIGHT, IMAGE_WIDTH = 64, 64   # frame size
CLASSES_LIST = ["exercise_1", "exercise_2", "exercise_3"]  # your class names
```

Then build and train a model:

```python
model = create_convlstm_model_functional()
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(x_train, y_train, validation_split=0.2, epochs=50, batch_size=4)
```

Here `x_train` has shape `(N, SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH, 3)` and `y_train` holds one-hot labels.

> The source file builds the functional model at the end of the file, so define the constants above before running it. The baseline `create_convlstm_model()` also needs `from keras.models import Sequential`.

## Citation

If you use this code or build on the paper, please cite:

```bibtex
@inproceedings{hossain2023physiotherapy,
  author    = {Hossain, Manik and Siraj, Sumaiya Binte and Haque, Md. Mominul and Song, Gihun and Ryu, Byungyong and Bin Iqbal, Md. Tauhid},
  title     = {Physiotherapy Exercise Classification by Exploring Knowledge Distillation with Attention Modules},
  booktitle = {2023 International Conference on Next-Generation Computing, IoT and Machine Learning (NCIM)},
  address   = {Gazipur, Bangladesh},
  pages     = {1--11},
  year      = {2023},
  publisher = {IEEE},
  doi       = {10.1109/NCIM59001.2023.10212747}
}
```

> M. Hossain, S. B. Siraj, M. M. Haque, G. Song, B. Ryu, and M. T. Bin Iqbal, "Physiotherapy Exercise Classification by Exploring Knowledge Distillation with Attention Modules," in *Proc. 2023 Int. Conf. on Next-Generation Computing, IoT and Machine Learning (NCIM)*, Gazipur, Bangladesh, 2023, pp. 1–11, doi: [10.1109/NCIM59001.2023.10212747](https://doi.org/10.1109/NCIM59001.2023.10212747).

## License

This project is released under the [MIT License](LICENSE).
