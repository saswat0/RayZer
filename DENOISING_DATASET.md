# Denoising Dataset Integration for RayZer

This document describes the integration of a denoising dataset into the RayZer training pipeline.

## Overview

The denoising task trains RayZer to clean noisy images by leveraging:
- **Input 1**: A noisy target image with known camera parameters
- **Input 2**: A clean reference view with known camera parameters
- **Output**: A denoised version of the target image

The model learns to use the reference view and camera geometry to denoise the target image.

## Dataset Structure

Your dataset should be organized as follows:

```
dataset_root/
├── scene_001/
│   ├── subfolder_1/
│   │   ├── metadata.json
│   │   ├── images/
│   │   │   ├── noisy_img_001.jpg
│   │   │   ├── reference_img_001.jpg
│   │   │   ├── gt_img_001.jpg
│   │   │   └── ...
│   └── subfolder_2/
│       └── metadata.json
├── scene_002/
│   └── ...
└── scene_N/
```

### metadata.json Format

Each `metadata.json` file should contain a list of samples:

```json
[
  {
    "pred_image_path": "path/to/noisy_image.jpg",
    "gt_image_path": "path/to/ground_truth_clean_image.jpg",
    "cam_id": "camera_identifier",
    "K": [fx, 0, cx, 0, fy, cy, 0, 0, 1],
    "w2c": [w2c_00, w2c_01, ..., w2c_33],
    "nearest_cameras": [
      {
        "image_path": "path/to/reference_image.jpg",
        "K": [fx, 0, cx, 0, fy, cy, 0, 0, 1],
        "w2c": [w2c_00, w2c_01, ..., w2c_33]
      }
    ]
  },
  ...
]
```

**Fields:**
- `pred_image_path`: Path to the noisy input image (relative to dataset_root)
- `gt_image_path`: Path to the ground truth clean image (relative to dataset_root)
- `K`: Camera intrinsic matrix (3x3, flattened)
- `w2c`: World-to-camera extrinsic matrix (4x4, flattened)
- `nearest_cameras`: List of reference views (currently uses the first one)
  - `image_path`: Path to reference image
  - `K`: Reference camera intrinsics
  - `w2c`: Reference camera extrinsics

**Note:** The dataset applies a 1/4 scaling to intrinsics by default. Adjust the `img_scaling_matrix` in `dataset_denoising.py` if your images are not downscaled.

## Setup

### 1. Install Dependencies

The denoising dataset uses standard dependencies already required by RayZer:
- PyTorch
- torchvision
- PIL
- numpy

### 2. Prepare Your Dataset

Organize your dataset according to the structure above. Each scene should have one or more `metadata.json` files containing sample information.

### 3. Update Configuration

Edit `configs/rayzer_denoising.yaml` and update the dataset path:

```yaml
training:
  dataset_path: /path/to/your/denoising/dataset
```

### 4. Test Dataset Loading

Run the test script to verify your dataset is correctly formatted:

```bash
python test_denoising_dataset.py --dataset_path /path/to/your/denoising/dataset
```

This will run a series of tests to ensure:
- Dataset structure is correct
- Metadata files are properly formatted
- Samples can be loaded
- DataLoader integration works

## Training

### Basic Training

Train the model with the denoising dataset:

```bash
python train.py --config configs/rayzer_denoising.yaml
```

### Multi-GPU Training

For distributed training across multiple GPUs:

```bash
torchrun --nproc_per_node=8 train.py --config configs/rayzer_denoising.yaml
```

### Key Configuration Parameters

Important parameters in `configs/rayzer_denoising.yaml`:

```yaml
training:
  # Dataset
  dataset_name: data.dataset_denoising.DenoisingDatasetWrapper
  dataset_path: /path/to/dataset
  val_scenes: 4          # Number of scenes for validation
  seed: 42              # Random seed for train/val split

  # Model input/output
  num_views: 3          # Total views (noisy, reference, gt)
  num_input_views: 2    # Input views (noisy + reference)
  num_target_views: 1   # Target views (gt)

  # Training
  batch_size_per_gpu: 8
  lr: 0.0004
  train_steps: 100000

  # Loss weights
  l2_loss_weight: 1.0
  lpips_loss_weight: 0.0
  perceptual_loss_weight: 0.2
```

## Dataset API

### Using the Dataset Directly

```python
from data.dataset_denoising import get_train_dataset_denoising

# Create train and validation datasets
train_dataset, val_dataset = get_train_dataset_denoising(
    dataset_root='/path/to/dataset',
    crop_size=(256, 256),
    val_scenes=4,
    seed=42
)

# Load a sample
sample = train_dataset[0]
# sample contains:
#   - image: [3, 3, H, W] - (noisy, reference, gt) x RGB
#   - c2w: [3, 4, 4] - camera-to-world matrices
#   - fxfycxcy: [3, 4] - camera intrinsics
#   - index: [3, 2] - (view_idx, scene_idx)
#   - scene_name: str - scene identifier
```

### Data Transforms

The dataset includes several transform classes for data augmentation:

**Training transforms:**
- `TripleResize`: Ensures minimum size
- `TripleRandomCropWithOffset`: Random crop (with offset tracking)
- `TripleRandomHorizontalFlip`: Random horizontal flip
- `TripleRandomVerticalFlip`: Random vertical flip
- `TripleToTensor`: Convert to tensor (range [0, 1])

**Validation/Test transforms:**
- `TripleResize`: Ensures minimum size
- `TripleCenterCropWithOffset`: Center crop (with offset tracking)
- `TripleToTensor`: Convert to tensor

### Custom Transforms

You can create custom triple transforms:

```python
class TripleCustomTransform:
    def __init__(self, param):
        self.param = param

    def __call__(self, img1, img2, img3):
        # Apply same transform to all three images
        img1 = self.transform(img1)
        img2 = self.transform(img2)
        img3 = self.transform(img3)
        return img1, img2, img3
```

## Data Format Details

### Image Format
- **Range**: [0, 1] (float32)
- **Channels**: RGB (3 channels)
- **No normalization**: Unlike typical ImageNet normalization, RayZer expects raw [0, 1] values

### Camera Format
- **Intrinsics (fxfycxcy)**: `[fx, fy, cx, cy]`
  - Adjusted for image crops and resizing
- **Extrinsics (c2w)**: 4x4 camera-to-world matrix
  - Converted from w2c using `np.linalg.inv`

### View Organization
The dataset returns 3 views per sample:
1. **View 0**: Noisy input image (to be denoised)
2. **View 1**: Reference image (clean reference view)
3. **View 2**: Ground truth (clean target, same viewpoint as noisy)

During training, RayZer uses views 0-1 as input and learns to predict view 2.

## Troubleshooting

### Empty Dataset
If you get "No samples found" errors:
- Check that `metadata.json` files exist in scene subdirectories
- Verify the JSON format matches the expected structure
- Ensure image paths in metadata.json are correct (relative to dataset_root)

### Shape Mismatches
If you encounter shape errors:
- Verify your K matrices are 3x3 (9 elements when flattened)
- Verify your w2c matrices are 4x4 (16 elements when flattened)
- Check that all images have the same dimensions

### Out of Memory
If training runs out of memory:
- Reduce `batch_size_per_gpu` in the config
- Reduce `image_size` (currently 256)
- Increase `grad_accum_steps` to maintain effective batch size

### Image Scaling Issues
The dataset applies a 1/4 scale to intrinsics by default. If your images are not scaled:
- Edit the `img_scaling_matrix` in `data/dataset_denoising.py`:
```python
# No scaling
img_scaling_matrix = np.array(
    [[1, 0, 0],
     [0, 1, 0],
     [0, 0, 1]]
).astype(np.float32)
```

## Implementation Notes

### Compatibility with RayZer
The denoising dataset is designed to be compatible with the existing RayZer architecture:
- Returns data in the same format as `dataset_scene.py`
- Works with the existing training loop in `train.py`
- Supports curriculum learning interface (via `update_iteration()`)

### Key Differences from Original Dataset
1. **Fixed view structure**: Always 3 views (noisy, reference, gt) instead of variable views
2. **No temporal selection**: Uses pre-defined view pairs instead of sampling from video sequences
3. **Custom transforms**: Handles synchronized transforms for image triplets

## Citation

If you use this denoising dataset integration, please cite the RayZer paper:

```bibtex
@inproceedings{jiang2025rayzer,
  title={RayZer: Large View Synthesis with Self-Supervised Pose Estimation},
  author={Jiang, Hanwen and others},
  booktitle={ICCV},
  year={2025}
}
```
