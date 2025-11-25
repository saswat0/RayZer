import os
import json
import random
from pathlib import Path
from PIL import Image
import numpy as np

import torch
from torch.utils.data import Dataset

import torch
import torchvision
import torchvision.transforms as transforms

import random
from PIL import Image

class TripleRandomCropWithOffset:
    # Random crop three images at same location and return crop offset
    def __init__(self, size):
        self.size = size  # (H, W)

    def __call__(self, img1, img2, img3):
        w, h = img1.size
        crop_h, crop_w = self.size

        if w == crop_w and h == crop_h:
            return img1, img2, img3, 0, 0

        top = random.randint(0, max(0, h - crop_h))
        left = random.randint(0, max(0, w - crop_w))

        img1 = transforms.functional.crop(img1, top, left, crop_h, crop_w)
        img2 = transforms.functional.crop(img2, top, left, crop_h, crop_w)
        img3 = transforms.functional.crop(img3, top, left, crop_h, crop_w)

        return img1, img2, img3, left, top


class TripleCenterCropWithOffset:
    # Center crop three images and return crop offset
    def __init__(self, size):
        self.size = size  # (H, W)

    def __call__(self, img1, img2, img3):
        w, h = img1.size
        crop_h, crop_w = self.size

        top = (h - crop_h) // 2
        left = (w - crop_w) // 2

        img1 = transforms.functional.crop(img1, top, left, crop_h, crop_w)
        img2 = transforms.functional.crop(img2, top, left, crop_h, crop_w)
        img3 = transforms.functional.crop(img3, top, left, crop_h, crop_w)

        return img1, img2, img3, left, top


class TripleComposeWithOffset:
    # Apply transforms and track crop offsets
    def __init__(self, transforms_list):
        self.transforms = transforms_list

    def __call__(self, img1, img2, img3):
        x_offset, y_offset = 0, 0
        for t in self.transforms:
            if isinstance(t, (TripleRandomCropWithOffset, TripleCenterCropWithOffset)):
                img1, img2, img3, x_off, y_off = t(img1, img2, img3)
                x_offset, y_offset = x_off, y_off
            else:
                img1, img2, img3 = t(img1, img2, img3)
        return img1, img2, img3, x_offset, y_offset


class TripleCompose:
    # Apply same transform to three images
    def __init__(self, transforms_list):
        self.transforms = transforms_list

    def __call__(self, img1, img2, img3):
        for t in self.transforms:
            img1, img2, img3 = t(img1, img2, img3)
        return img1, img2, img3


class TripleResize:
    # Resize three images to ensure minimum size
    def __init__(self, min_size):
        self.min_size = min_size  # (H, W)

    def __call__(self, img1, img2, img3):
        w, h = img1.size
        min_h, min_w = self.min_size

        if h >= min_h and w >= min_w:
            return img1, img2, img3

        scale_h = min_h / h
        scale_w = min_w / w
        scale = max(scale_h, scale_w)

        new_h = max(int(h * scale) + 1, min_h)
        new_w = max(int(w * scale) + 1, min_w)

        img1 = img1.resize((new_w, new_h), Image.LANCZOS)
        img2 = img2.resize((new_w, new_h), Image.LANCZOS)
        img3 = img3.resize((new_w, new_h), Image.LANCZOS)

        return img1, img2, img3


class TripleRandomCrop:
    # Random crop three images at same location
    def __init__(self, size):
        self.size = size  # (H, W)

    def __call__(self, img1, img2, img3):
        w, h = img1.size
        crop_h, crop_w = self.size

        if w == crop_w and h == crop_h:
            return img1, img2, img3

        top = random.randint(0, max(0, h - crop_h))
        left = random.randint(0, max(0, w - crop_w))

        img1 = transforms.functional.crop(img1, top, left, crop_h, crop_w)
        img2 = transforms.functional.crop(img2, top, left, crop_h, crop_w)
        img3 = transforms.functional.crop(img3, top, left, crop_h, crop_w)

        return img1, img2, img3


class TripleCenterCrop:
    # Center crop three images
    def __init__(self, size):
        self.size = size  # (H, W)

    def __call__(self, img1, img2, img3):
        img1 = transforms.functional.center_crop(img1, self.size)
        img2 = transforms.functional.center_crop(img2, self.size)
        img3 = transforms.functional.center_crop(img3, self.size)
        return img1, img2, img3


class TripleRandomHorizontalFlip:
    # Randomly flip three images horizontally
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img1, img2, img3):
        if random.random() < self.p:
            img1 = transforms.functional.hflip(img1)
            img2 = transforms.functional.hflip(img2)
            img3 = transforms.functional.hflip(img3)
        return img1, img2, img3


class TripleRandomVerticalFlip:
    # Randomly flip three images vertically
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img1, img2, img3):
        if random.random() < self.p:
            img1 = transforms.functional.vflip(img1)
            img2 = transforms.functional.vflip(img2)
            img3 = transforms.functional.vflip(img3)
        return img1, img2, img3


class TripleToTensor:
    # Convert three PIL images to tensors (range [0, 1])
    # Note: RayZer expects images in [0, 1] range without ImageNet normalization
    def __init__(self):
        self.to_tensor = transforms.ToTensor()

    def __call__(self, img1, img2, img3):
        img1 = self.to_tensor(img1)
        img2 = self.to_tensor(img2)
        img3 = self.to_tensor(img3)
        return img1, img2, img3


class TripleColorJitter:
    # Apply color jitter to three images with same parameters
    def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1):
        self.color_jitter = transforms.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue
        )

    def __call__(self, img1, img2, img3):
        fn_idx, brightness, contrast, saturation, hue = \
            transforms.ColorJitter.get_params(
                self.color_jitter.brightness,
                self.color_jitter.contrast,
                self.color_jitter.saturation,
                self.color_jitter.hue
            )

        for fn_id in fn_idx:
            if fn_id == 0 and brightness is not None:
                img1 = transforms.functional.adjust_brightness(img1, brightness)
                img2 = transforms.functional.adjust_brightness(img2, brightness)
                img3 = transforms.functional.adjust_brightness(img3, brightness)
            elif fn_id == 1 and contrast is not None:
                img1 = transforms.functional.adjust_contrast(img1, contrast)
                img2 = transforms.functional.adjust_contrast(img2, contrast)
                img3 = transforms.functional.adjust_contrast(img3, contrast)
            elif fn_id == 2 and saturation is not None:
                img1 = transforms.functional.adjust_saturation(img1, saturation)
                img2 = transforms.functional.adjust_saturation(img2, saturation)
                img3 = transforms.functional.adjust_saturation(img3, saturation)
            elif fn_id == 3 and hue is not None:
                img1 = transforms.functional.adjust_hue(img1, hue)
                img2 = transforms.functional.adjust_hue(img2, hue)
                img3 = transforms.functional.adjust_hue(img3, hue)

        return img1, img2, img3


def denormalize_image(img):
    # Images are already in [0, 1] range, just clamp
    img = torch.clamp(img, 0, 1)
    return img


def get_train_transforms(crop_size):
    return TripleComposeWithOffset([
        TripleResize(crop_size),
        TripleRandomCropWithOffset(crop_size),
        TripleRandomHorizontalFlip(p=0.5),
        TripleRandomVerticalFlip(p=0.5),
        TripleToTensor(),
    ])


def get_val_transforms(crop_size):
    return TripleComposeWithOffset([
        TripleResize(crop_size),
        TripleCenterCropWithOffset(crop_size),
        TripleToTensor(),
    ])


def get_test_transforms(crop_size=None):
    if crop_size is None:
        return TripleComposeWithOffset([
            TripleToTensor(),
        ])
    else:
        return TripleComposeWithOffset([
            TripleResize(crop_size),
            TripleCenterCropWithOffset(crop_size),
            TripleToTensor(),
        ])


class DenoisingDataset(Dataset):
    def __init__(self, root_dir, scene_names, transform=None):
        """
        Args:
            root_dir: Path to dataset root
            scene_names: List of scene names to include
            transform: Transform to apply (should handle 3 images)
        """
        self.root_dir = Path(root_dir)
        self.transform = transform

        # hacky fix to account for 1/4th resize
        img_scaling_matrix = np.array(
            [[1/4, 0 , 0],
            [0, 1/4, 0],
            [0, 0, 1]]
        ).astype(np.float32)

        self.samples = []
        for scene_name in scene_names:
            scene_path = self.root_dir / scene_name
            if not scene_path.exists():
                print(f"Warning: Scene {scene_name} not found at {scene_path}")
                continue

            # get all metadata.json files in this scene
            metadata_files = sorted(scene_path.glob('*/metadata.json'))

            for metadata_file in metadata_files:
                with open(metadata_file, 'r') as f:
                    metadata_list = json.load(f)

                for entry in metadata_list:
                    nearest_cam = entry['nearest_cameras'][0]

                    sample = {
                        'noisy_image_path': entry['pred_image_path'],
                        'reference_image_path': nearest_cam['image_path'],
                        'w2c_reference': np.array(nearest_cam['w2c']).reshape(4, 4).T.astype(np.float32),
                        'K_reference': img_scaling_matrix @ np.array(nearest_cam['K']).reshape(3, 3).astype(np.float32),
                        'gt_image_path': entry['gt_image_path'],
                        'cam_id': entry['cam_id'],
                        'K_noisy': img_scaling_matrix @ np.array(entry['K']).reshape(3, 3).astype(np.float32),
                        'w2c_noisy': np.array(entry['w2c']).reshape(4, 4).T.astype(np.float32),
                    }
                    self.samples.append(sample)

        print(f"Loaded {len(self.samples)} samples from {len(scene_names)} scenes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        noisy_img = Image.open(sample['noisy_image_path']).convert('RGB')
        reference_img = Image.open(sample['reference_image_path']).convert('RGB')
        gt_img = Image.open(sample['gt_image_path']).convert('RGB')

        W, H = noisy_img.size

        if self.transform is not None:
            noisy_img, reference_img, gt_img, x_offset, y_offset = self.transform(
                noisy_img, reference_img, gt_img
            )
        else:
            x_offset, y_offset = 0, 0

        # Stack images: [3, 3, H, W] - (noisy, reference, gt)
        images = torch.stack([noisy_img, reference_img, gt_img], dim=0)

        # Convert K matrices to fxfycxcy format and adjust for crop offset
        # K is [3, 3] matrix: [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
        K_noisy = sample['K_noisy']
        K_reference = sample['K_reference']

        fx_noisy = K_noisy[0, 0]
        fy_noisy = K_noisy[1, 1]
        cx_noisy = K_noisy[0, 2] - x_offset
        cy_noisy = K_noisy[1, 2] - y_offset

        fx_ref = K_reference[0, 0]
        fy_ref = K_reference[1, 1]
        cx_ref = K_reference[0, 2] - x_offset
        cy_ref = K_reference[1, 2] - y_offset

        # For gt, use same intrinsics as noisy (since gt is the clean version of noisy)
        intrinsics_noisy = torch.tensor([fx_noisy, fy_noisy, cx_noisy, cy_noisy], dtype=torch.float32)
        intrinsics_ref = torch.tensor([fx_ref, fy_ref, cx_ref, cy_ref], dtype=torch.float32)
        intrinsics_gt = torch.tensor([fx_noisy, fy_noisy, cx_noisy, cy_noisy], dtype=torch.float32)

        intrinsics = torch.stack([intrinsics_noisy, intrinsics_ref, intrinsics_gt], dim=0)  # [3, 4]

        # Convert w2c to c2w
        w2c_noisy = sample['w2c_noisy']
        w2c_reference = sample['w2c_reference']

        c2w_noisy = np.linalg.inv(w2c_noisy)
        c2w_reference = np.linalg.inv(w2c_reference)
        c2w_gt = c2w_noisy  # gt has same camera pose as noisy

        c2ws = torch.from_numpy(np.stack([c2w_noisy, c2w_reference, c2w_gt], axis=0)).float()  # [3, 4, 4]

        # Create indices: [view_idx, scene_idx]
        # For denoising, we have 3 views: noisy, reference, gt
        indices = torch.tensor([
            [0, idx],  # noisy view
            [1, idx],  # reference view
            [2, idx],  # gt view
        ], dtype=torch.long)

        # Return in RayZer-compatible format
        return {
            'image': images,  # [3, 3, H, W]
            'c2w': c2ws,  # [3, 4, 4]
            'fxfycxcy': intrinsics,  # [3, 4]
            'index': indices,  # [3, 2]
            'scene_name': f"denoising_scene_{idx}",
        }


def get_scene_names(root_dir):
    root_path = Path(root_dir)
    scene_names = sorted([d.name for d in root_path.iterdir() if d.is_dir()])
    return scene_names


def create_train_val_split(root_dir, val_scenes=4, seed=42):
    """
    Args:
        root_dir: Path to dataset root
        val_scenes: Number of scenes for validation
        seed: repodicibility

    Returns:
        train_scenes, val_scenes: Lists of scene names
    """
    all_scenes = get_scene_names(root_dir)

    if len(all_scenes) == 0:
        raise ValueError(f"No scenes found in {root_dir}")

    random.seed(seed)
    val_scene_names = random.sample(all_scenes, min(val_scenes, len(all_scenes)))
    train_scene_names = [s for s in all_scenes if s not in val_scene_names]

    print(f"Total scenes: {len(all_scenes)}")
    print(f"Training scenes: {len(train_scene_names)}")
    print(f"Validation scenes: {len(val_scene_names)}")
    print(f"Val scene names: {val_scene_names}")

    return train_scene_names, val_scene_names


def get_train_dataset_denoising(dataset_root, crop_size=(224, 224), val_scenes=4, seed=42):
    """
    Args:
        dataset_root: Path to dataset root
        crop_size: (H, W) for training crops
        val_scenes: Number of scenes for validation
        seed: Random seed

    Returns:
        train_dataset, val_dataset
    """
    # abstraction looks redundant but is necessary. Don't remove it
    train_scene_names, val_scene_names = create_train_val_split(
        dataset_root, val_scenes=val_scenes, seed=seed
    )

    train_dataset = DenoisingDataset(
        root_dir=dataset_root,
        scene_names=train_scene_names,
        transform=get_train_transforms(crop_size)
    )

    val_dataset = DenoisingDataset(
        root_dir=dataset_root,
        scene_names=val_scene_names,
        transform=get_val_transforms(crop_size)
    )

    return train_dataset, val_dataset


def get_test_dataset_denoising(dataset_root, crop_size=None, scene_names=None):
    """
    Args:
        dataset_root: Path to dataset root
        crop_size: (H, W) for crops, or None for full images
        scene_names: List of scene names, or None for all scenes

    Returns:
        test_dataset
    """
    if scene_names is None:
        scene_names = get_scene_names(dataset_root)

    test_dataset = DenoisingDataset(
        root_dir=dataset_root,
        scene_names=scene_names,
        transform=get_test_transforms(crop_size)
    )

    return test_dataset


class DenoisingDatasetWrapper:
    """
    Wrapper class for DenoisingDataset that takes a config object
    Compatible with RayZer training script
    """
    def __init__(self, config):
        self.config = config

        # Get dataset parameters from config
        dataset_root = config.training.dataset_path
        crop_size = (config.model.image_tokenizer.image_size, config.model.image_tokenizer.image_size)
        val_scenes = config.training.get('val_scenes', 4)
        seed = config.training.get('seed', 42)

        # Create train/val split
        train_scene_names, val_scene_names = create_train_val_split(
            dataset_root, val_scenes=val_scenes, seed=seed
        )

        # Use train scenes for training
        self.dataset = DenoisingDataset(
            root_dir=dataset_root,
            scene_names=train_scene_names,
            transform=get_train_transforms(crop_size)
        )

        print(f"Initialized DenoisingDatasetWrapper with {len(self.dataset)} samples")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

    def update_iteration(self, iteration):
        """Placeholder for curriculum learning compatibility"""
        pass
