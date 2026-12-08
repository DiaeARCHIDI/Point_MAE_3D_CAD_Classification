import argparse
import time
import os

import numpy as np
import torch
import torch.nn as nn
import trimesh

from tools import builder
from utils.config import cfg_from_yaml_file

# ============================================================
# ModelNet40 class names
# ============================================================

CLASS_NAMES = [
    "airplane",
    "bathtub",
    "bed",
    "bench",
    "bookshelf",
    "bottle",
    "bowl",
    "car",
    "chair",
    "cone",
    "cup",
    "curtain",
    "desk",
    "door",
    "dresser",
    "flower_pot",
    "glass_box",
    "guitar",
    "keyboard",
    "lamp",
    "laptop",
    "mantel",
    "monitor",
    "night_stand",
    "person",
    "piano",
    "plant",
    "radio",
    "range_hood",
    "sink",
    "sofa",
    "stairs",
    "stool",
    "table",
    "tent",
    "toilet",
    "tv_stand",
    "vase",
    "wardrobe",
    "xbox",
]


# ============================================================
# CPU implementation of Farthest Point Sampling
# ============================================================


def farthest_point_sampling(xyz, n_samples):
    """
    xyz: (B, N, 3)
    returns: (B, n_samples)
    """

    B, N, _ = xyz.shape
    device = xyz.device

    centroids = torch.zeros(B, n_samples, dtype=torch.long, device=device)

    distances = torch.full((B, N), float("inf"), device=device)

    farthest = torch.zeros(B, dtype=torch.long, device=device)
    batch_indices = torch.arange(B, device=device)

    for i in range(n_samples):
        centroids[:, i] = farthest

        centroid = xyz[batch_indices, farthest].unsqueeze(1)

        dist = torch.sum((xyz - centroid) ** 2, dim=-1)

        distances = torch.minimum(distances, dist)

        farthest = torch.max(distances, dim=-1)[1]

    return centroids


# ============================================================
# CPU replacement for Point-MAE Group
# ============================================================


class CPUGroup(nn.Module):
    """
    CPU implementation of Point-MAE local grouping.

    Replaces CUDA FPS and KNN with PyTorch operations.
    """

    def __init__(self, num_group, group_size):
        super().__init__()

        self.num_group = num_group
        self.group_size = group_size

    def forward(self, xyz):

        B, N, _ = xyz.shape

        if N < self.num_group:
            raise ValueError(
                f"Input has {N} points, but " f"{self.num_group} groups are required."
            )

        # Select group centers using FPS
        center_indices = farthest_point_sampling(xyz, self.num_group)

        batch_indices = torch.arange(B, device=xyz.device).view(B, 1)

        centers = xyz[batch_indices, center_indices]

        # Find nearest neighbors for each center
        distances = torch.cdist(centers, xyz)

        neighbor_indices = torch.topk(
            distances, k=min(self.group_size, N), dim=-1, largest=False
        ).indices

        # Gather local neighborhoods
        batch_indices = torch.arange(B, device=xyz.device).view(B, 1, 1)

        neighborhoods = xyz[batch_indices, neighbor_indices]

        # Center local neighborhoods
        neighborhoods = neighborhoods - centers.unsqueeze(2)

        return neighborhoods, centers


# ============================================================
# Load and preprocess OBJ mesh
# ============================================================


def load_obj_point_cloud(obj_path, num_points=1024):

    if not os.path.isfile(obj_path):
        raise FileNotFoundError(f"OBJ file not found: {obj_path}")

    mesh = trimesh.load(obj_path, force="mesh", process=True)

    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("The OBJ file does not contain a valid mesh.")

    if len(mesh.vertices) == 0:
        raise ValueError("The mesh contains no vertices.")

    if len(mesh.faces) > 0:
        points, _ = trimesh.sample.sample_surface(mesh, num_points)
    else:
        # Fallback for meshes without faces
        vertices = np.asarray(mesh.vertices)

        indices = np.random.choice(
            len(vertices), num_points, replace=len(vertices) < num_points
        )

        points = vertices[indices]

    points = np.asarray(points, dtype=np.float32)

    # Center the point cloud
    points = points - np.mean(points, axis=0)

    # Normalize to unit sphere
    scale = np.max(np.linalg.norm(points, axis=1))

    if scale > 1e-8:
        points = points / scale

    return torch.from_numpy(points).float()


# ============================================================
# Load pretrained checkpoint
# ============================================================


def load_checkpoint(model, checkpoint_path):

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Support common checkpoint formats
    if isinstance(checkpoint, dict):
        for key in ("base_model", "model", "state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint format.")

    state_dict = {}

    for key, value in checkpoint.items():

        # Remove distributed training prefix
        new_key = key

        if new_key.startswith("module."):
            new_key = new_key[len("module.") :]

        state_dict[new_key] = value

    incompatible = model.load_state_dict(state_dict, strict=False)

    loaded_keys = set(model.state_dict()) & set(state_dict)

    if not loaded_keys:
        raise RuntimeError(
            "No checkpoint parameters matched the model. "
            "Check the architecture and checkpoint format."
        )

    if incompatible.missing_keys:
        print(
            f"WARNING: {len(incompatible.missing_keys)} "
            "model parameters were not loaded."
        )

    if incompatible.unexpected_keys:
        print(
            f"WARNING: {len(incompatible.unexpected_keys)} "
            "checkpoint parameters were not used."
        )

    print(f"Loaded {len(loaded_keys)} matching parameter tensors.")

    return model


# ============================================================
# Build Point-MAE model
# ============================================================


def build_model(config_path, checkpoint_path):

    config = cfg_from_yaml_file(config_path)

    # Build the original Point-MAE architecture
    model = builder.model_builder(config.model)

    # Load pretrained weights
    model = load_checkpoint(model, checkpoint_path)

    # Replace CUDA grouping operations with CPU operations
    if hasattr(model, "group_divider"):

        num_group = model.group_divider.num_group
        group_size = model.group_divider.group_size

        model.group_divider = CPUGroup(num_group=num_group, group_size=group_size)

        print("Using CPU-based FPS and KNN.")

    else:
        raise AttributeError(
            "Could not find model.group_divider. "
            "Check the Point-MAE model implementation."
        )

    model = model.cpu()
    model.eval()

    return model


# ============================================================
# Run inference
# ============================================================


def predict(model, point_cloud):

    point_cloud = point_cloud.unsqueeze(0)

    with torch.no_grad():

        output = model(point_cloud)

        # Support models returning tuples or dictionaries
        if isinstance(output, (tuple, list)):
            output = output[0]

        if isinstance(output, dict):
            if "logits" in output:
                output = output["logits"]
            else:
                raise ValueError("Model output dictionary has no 'logits' key.")

        probabilities = torch.softmax(output, dim=-1)

        confidence, predicted_class = torch.max(probabilities, dim=-1)

    class_id = predicted_class.item()

    if class_id >= len(CLASS_NAMES):
        raise ValueError(f"Unexpected predicted class index: {class_id}")

    return {
        "class_id": class_id,
        "class_name": CLASS_NAMES[class_id],
        "confidence": confidence.item(),
        "logits": output,
    }


# ============================================================
# Main
# ============================================================


def main():

    parser = argparse.ArgumentParser(
        description="Point-MAE inference on OBJ CAD models"
    )

    parser.add_argument("--obj", type=str, required=True, help="Path to input OBJ mesh")

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to pretrained Point-MAE checkpoint",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="cfgs/finetune_modelnet.yaml",
        help="Point-MAE ModelNet40 configuration",
    )

    parser.add_argument("--num_points", type=int, default=1024)

    args = parser.parse_args()

    print("\n========== Point-MAE Inference ==========\n")

    # Load model
    print("Loading pretrained model...")

    model = build_model(args.config, args.checkpoint)

    # Load and preprocess mesh
    print("\nLoading OBJ mesh...")

    point_cloud = load_obj_point_cloud(args.obj, args.num_points)

    print(f"Point cloud shape: {tuple(point_cloud.shape)}")

    # Inference
    print("\nRunning CPU inference...")

    start_time = time.perf_counter()

    result = predict(model, point_cloud)

    inference_time = time.perf_counter() - start_time

    # Results
    print("\n========== Prediction ==========")

    print(f"Predicted class : {result['class_name']}")

    print(f"Class index     : {result['class_id']}")

    print(f"Confidence      : {result['confidence'] * 100:.2f}%")

    print(f"Inference time  : {inference_time:.4f} seconds")

    print("\n================================\n")


if __name__ == "__main__":
    main()
