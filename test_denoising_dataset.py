#!/usr/bin/env python3
"""
Test script for denoising dataset loading
Usage: python test_denoising_dataset.py --dataset_path /path/to/dataset
"""

import argparse
import torch
from data.dataset_denoising import (
    get_train_dataset_denoising,
    get_test_dataset_denoising,
    DenoisingDataset,
    get_train_transforms,
)


def test_basic_dataset_loading(dataset_path):
    """Test basic dataset loading without transforms"""
    print("\n" + "="*50)
    print("Test 1: Basic Dataset Loading")
    print("="*50)

    from data.dataset_denoising import get_scene_names, create_train_val_split

    # Get scene names
    try:
        all_scenes = get_scene_names(dataset_path)
        print(f"Found {len(all_scenes)} scenes: {all_scenes[:5]}...")

        if len(all_scenes) == 0:
            print(f"ERROR: No scenes found in {dataset_path}")
            print("Please check that the dataset path is correct and contains scene directories.")
            return False

        # Test train/val split
        train_scenes, val_scenes = create_train_val_split(dataset_path, val_scenes=2, seed=42)
        print(f"Train scenes: {len(train_scenes)}")
        print(f"Val scenes: {len(val_scenes)}")
        print(f"Val scene names: {val_scenes}")

        # Create minimal dataset with first scene
        test_scene = train_scenes[0] if train_scenes else all_scenes[0]
        print(f"\nTesting with scene: {test_scene}")

        dataset = DenoisingDataset(
            root_dir=dataset_path,
            scene_names=[test_scene],
            transform=None
        )

        print(f"Dataset length: {len(dataset)}")

        if len(dataset) == 0:
            print(f"ERROR: No samples found in scene {test_scene}")
            print("Please check that the scene has metadata.json files with proper structure.")
            return False

        print("\n✓ Basic dataset loading successful!")
        return True

    except Exception as e:
        print(f"ERROR: Failed to load dataset: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dataset_with_transforms(dataset_path):
    """Test dataset with transforms"""
    print("\n" + "="*50)
    print("Test 2: Dataset with Transforms")
    print("="*50)

    try:
        train_dataset, val_dataset = get_train_dataset_denoising(
            dataset_root=dataset_path,
            crop_size=(256, 256),
            val_scenes=2,
            seed=42
        )

        print(f"Train dataset size: {len(train_dataset)}")
        print(f"Val dataset size: {len(val_dataset)}")

        if len(train_dataset) == 0:
            print("ERROR: Train dataset is empty")
            return False

        print("\n✓ Dataset with transforms loaded successfully!")
        return True

    except Exception as e:
        print(f"ERROR: Failed to load dataset with transforms: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_single_sample(dataset_path):
    """Test loading a single sample"""
    print("\n" + "="*50)
    print("Test 3: Single Sample Loading")
    print("="*50)

    try:
        train_dataset, _ = get_train_dataset_denoising(
            dataset_root=dataset_path,
            crop_size=(256, 256),
            val_scenes=2,
            seed=42
        )

        if len(train_dataset) == 0:
            print("ERROR: Train dataset is empty, cannot test sample loading")
            return False

        # Load first sample
        sample = train_dataset[0]

        print("\nSample keys:", sample.keys())
        print("\nSample shapes:")
        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: {value.shape}, dtype: {value.dtype}")
                if key == 'image':
                    print(f"    Image range: [{value.min():.3f}, {value.max():.3f}]")
            else:
                print(f"  {key}: {value}")

        # Verify expected format
        assert sample['image'].shape[0] == 3, "Expected 3 views (noisy, reference, gt)"
        assert sample['image'].shape[1] == 3, "Expected 3 channels (RGB)"
        assert sample['c2w'].shape == (3, 4, 4), "Expected c2w shape (3, 4, 4)"
        assert sample['fxfycxcy'].shape == (3, 4), "Expected fxfycxcy shape (3, 4)"
        assert sample['index'].shape == (3, 2), "Expected index shape (3, 2)"

        print("\n✓ Single sample loading successful!")
        print("✓ All shape checks passed!")
        return True

    except Exception as e:
        print(f"ERROR: Failed to load single sample: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dataloader(dataset_path):
    """Test PyTorch DataLoader integration"""
    print("\n" + "="*50)
    print("Test 4: DataLoader Integration")
    print("="*50)

    try:
        from torch.utils.data import DataLoader

        train_dataset, _ = get_train_dataset_denoising(
            dataset_root=dataset_path,
            crop_size=(256, 256),
            val_scenes=2,
            seed=42
        )

        if len(train_dataset) == 0:
            print("ERROR: Train dataset is empty")
            return False

        dataloader = DataLoader(
            train_dataset,
            batch_size=2,
            shuffle=True,
            num_workers=0,
        )

        # Load one batch
        batch = next(iter(dataloader))

        print("\nBatch shapes:")
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: {value.shape}")
            else:
                print(f"  {key}: {type(value)}")

        # Verify batch format
        batch_size = 2
        assert batch['image'].shape[0] == batch_size, f"Expected batch size {batch_size}"
        assert batch['image'].shape[1] == 3, "Expected 3 views per sample"
        assert batch['c2w'].shape == (batch_size, 3, 4, 4), "Expected c2w batch shape"

        print("\n✓ DataLoader integration successful!")
        return True

    except Exception as e:
        print(f"ERROR: Failed DataLoader test: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="Test denoising dataset loading")
    parser.add_argument(
        '--dataset_path',
        type=str,
        required=True,
        help='Path to the denoising dataset root directory'
    )
    args = parser.parse_args()

    print("="*50)
    print("Denoising Dataset Test Suite")
    print("="*50)
    print(f"Dataset path: {args.dataset_path}")

    # Run all tests
    results = []
    results.append(("Basic Loading", test_basic_dataset_loading(args.dataset_path)))
    results.append(("Transforms", test_dataset_with_transforms(args.dataset_path)))
    results.append(("Single Sample", test_single_sample(args.dataset_path)))
    results.append(("DataLoader", test_dataloader(args.dataset_path)))

    # Print summary
    print("\n" + "="*50)
    print("Test Summary")
    print("="*50)
    for test_name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name:20s}: {status}")

    all_passed = all(passed for _, passed in results)
    print("\n" + "="*50)
    if all_passed:
        print("✓ All tests passed!")
        print("\nYou can now train the model with:")
        print(f"  python train.py --config configs/rayzer_denoising.yaml")
        print(f"\nMake sure to update the dataset_path in the config file:")
        print(f"  dataset_path: {args.dataset_path}")
    else:
        print("✗ Some tests failed. Please check the errors above.")
    print("="*50)

    return 0 if all_passed else 1


if __name__ == "__main__":
    exit(main())
