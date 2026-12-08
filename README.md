# Point-MAE: 3D CAD Model Inference

## Overview

This project builds upon [Point-MAE](https://github.com/Pang-Yatian/Point-MAE), a self-supervised learning framework for 3D point clouds introduced in *Masked Autoencoders for Point Cloud Self-supervised Learning* (ECCV 2022).

The objective is to apply a pretrained Point-MAE model to 3D CAD models represented as `.obj` files, enabling direct inference on mesh data.

The project implements an end-to-end inference pipeline that:
- Loads a 3D mesh from an `.obj` file.
- Samples a fixed number of points from its surface.
- Normalizes the resulting point cloud.
- Processes the point cloud using a pretrained Point-MAE encoder and classification head.
- Outputs the predicted ModelNet40 class and its confidence score.

## Methodology

### 1. Point-MAE Architecture

Point-MAE is a self-supervised learning framework based on masked autoencoders for point clouds.

Rather than processing raw point coordinates directly, the architecture:
1. Divides the input point cloud into local groups.
2. Encodes the visible groups using a Transformer encoder.
3. Reconstructs masked point-cloud regions through a decoder.
4. Learns geometric representations through a reconstruction objective.

For this project, we use a publicly available Point-MAE checkpoint fine-tuned for ModelNet40 classification.

### 2. CAD Mesh Preprocessing

The input consists of a 3D CAD model in `.obj` format.

The preprocessing pipeline consists of:

- **Mesh loading:** Reading the geometry using `trimesh`.
- **Surface sampling:** Sampling 1,024 points from the mesh surface.
- **Normalization:** Centering and scaling the point cloud to obtain a normalized representation.
- **Tensor conversion:** Preparing the point cloud as input to the Point-MAE network.

### 3. CPU-Based Inference

The original Point-MAE implementation relies on CUDA-based operations for certain point-cloud processing steps.

To enable CPU inference, the implementation replaces these operations with PyTorch-based alternatives:

- Farthest Point Sampling (FPS) implemented in PyTorch.
- Nearest-neighbor grouping using `torch.cdist`.

The resulting point cloud is passed through the pretrained Point-MAE classification network.

The model produces class logits, from which the predicted class and confidence score are obtained.

## Repository Structure

```text
Point_MAE_project/
│
├── cfgs/
│   └── finetune_modelnet.yaml
│
├── datasets/
├── models/
├── tools/
├── utils/
│
├── extensions/
│
├── inference_obj.py
├── main.py
├── requirements.txt
└── README.md
```

*The structure above illustrates the main components; adapt it to the actual files retained in your repository.*

## Running Inference

To run inference on a 3D CAD model:

```bash
python inference_obj.py --obj "data/my_model.obj" --checkpoint modelnet_1k.pth
```

The script performs mesh preprocessing, point-cloud sampling, normalization and classification.

The output includes:
- Predicted ModelNet40 class.
- Prediction confidence.
- Logits shape.
- Inference time.

## References

**Original paper**

Pang, Y., Wang, W., Tay, F. E. H., Liu, W., Tian, Y., and Yuan, L. (2022).

*Masked Autoencoders for Point Cloud Self-supervised Learning.*

European Conference on Computer Vision (ECCV 2022).

- [Paper (ECCV)](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136620591.pdf)
- [ArXiv](https://arxiv.org/abs/2203.06604)
- [Original implementation](https://github.com/Pang-Yatian/Point-MAE)

**Citation**

```bibtex
@inproceedings{pang2022masked,
  title={Masked autoencoders for point cloud self-supervised learning},
  author={Pang, Yatian and Wang, Wenxiao and Tay, Francis EH and Liu, Wei and Tian, Yonghong and Yuan, Li},
  booktitle={European Conference on Computer Vision},
  year={2022}
}
```