import torch
import numpy as np
import cv2
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, MutableMapping
from pathlib import Path
import torchvision.transforms as transforms
from PIL import Image


class RGBDCalorieDataset(Dataset):
    """
    Dataset class for RGB-Depth calorie estimation.
    Loads RGB images, depth maps, and calculates height maps for multi-modal input.
    """
    
    def __init__(
        self,
        data_dir: str,
        csv_path: str,
        image_size: int = 224,
        height_percentile: float = 95.0,
        rgb_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        rgb_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        augment: bool = True,
        skip_corrupted: bool = True,
        subset_indices: list = None,
        subset_sample_ids: list = None
    ):
        """
        Initialize the dataset.
        
        Args:
            data_dir: Path to the dataset directory
            csv_path: Path to the CSV file with calorie labels
            image_size: Target image size for resizing
            height_percentile: Percentile for calculating plate depth
            rgb_mean: Mean values for RGB normalization
            rgb_std: Standard deviation values for RGB normalization
            augment: Whether to apply data augmentation
            skip_corrupted: Whether to skip corrupted samples
            subset_indices: List of indices to use for subset (None for full dataset)
            subset_sample_ids: List of sample IDs to use for subset (None for full dataset)
        """
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.height_percentile = height_percentile
        self.rgb_mean = torch.tensor(rgb_mean).view(3, 1, 1)
        self.rgb_std = torch.tensor(rgb_std).view(3, 1, 1)
        self.augment = augment
        self.skip_corrupted = skip_corrupted
        
        # Load calorie labels
        self.labels_df = pd.read_csv(csv_path)
        self.sample_ids = self.labels_df['ID'].tolist()
        
        # Apply subset indices if provided
        if subset_indices is not None:
            self.sample_ids = [self.sample_ids[i] for i in subset_indices]
            self.labels_df = self.labels_df.iloc[subset_indices].reset_index(drop=True)
        
        # Apply subset sample IDs if provided
        if subset_sample_ids is not None:
            self.sample_ids = subset_sample_ids
            self.labels_df = self.labels_df[self.labels_df['ID'].isin(subset_sample_ids)].reset_index(drop=True)
        
        # Pre-filter corrupted samples if skip_corrupted is True
        if self.skip_corrupted:
            self._filter_corrupted_samples()
        
        # Define data augmentation transforms
        if augment:
            self.augment_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
            ])
        else:
            self.augment_transform = None
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.sample_ids)
    
    def __getitem__(self, index: int) -> MutableMapping[str, object]:
        """
        Get a sample from the dataset.
        
        Args:
            index: Sample index
            
        Returns:
            Dictionary containing image tensor and calorie label
        """
        sample_id = self.sample_ids[index]
        
        # Load multi-modal data (RGB + Depth)
        rgb_np = self._load_rgb(sample_id)
        depth_np = self._load_depth(sample_id)
        
        # Feature engineering: Calculate height map from depth
        depth_cm = depth_np.astype(np.float32) / 100.0  # Convert to centimeters
        plate_depth = float(np.percentile(depth_cm, self.height_percentile))
        height_cm = np.clip(plate_depth - depth_cm, a_min=0.0, a_max=None)
        
        # Convert to tensors and normalize
        rgb = torch.from_numpy(rgb_np).permute(2, 0, 1).float() / 255.0
        depth = torch.from_numpy(depth_cm).unsqueeze(0)
        height = torch.from_numpy(height_cm).unsqueeze(0)
        
        # Apply data augmentation
        if self.augment_transform is not None:
            rgb, depth, height = self.apply_augmentations(rgb, depth, height)
        
        # Normalize RGB channels
        rgb = (rgb - self.rgb_mean) / self.rgb_std
        depth_norm = self.normalize_depth(depth)
        height_norm = height / (height.max() + 1e-6)
        
        # Channel concatenation: RGB(3) + Depth(1) + Height(1) = 5 channels
        image = torch.cat([rgb, depth_norm, height_norm], dim=0)
        
        # Get calorie label
        calorie = self.labels_df[self.labels_df['ID'] == sample_id]['Value'].iloc[0]
        
        sample = {
            'image': image,
            'target': torch.tensor(calorie, dtype=torch.float32),
            'id': sample_id
        }
        
        return sample
    
    def _filter_corrupted_samples(self):
        """Pre-filter corrupted samples to avoid training issues."""
        print("Checking data integrity...")
        valid_samples = []
        corrupted_samples = []
        
        # Use tqdm for progress bar
        from tqdm import tqdm
        
        for sample_id in tqdm(self.sample_ids, desc="Validating samples", leave=False):
            rgb_path = self.data_dir / "color" / sample_id / "rgb.png"
            depth_path = self.data_dir / "depth_raw" / sample_id / "depth_raw.png"
            
            # Check if both files exist and are readable
            rgb_valid = self._check_image_validity(rgb_path)
            depth_valid = self._check_image_validity(depth_path)
            
            if rgb_valid and depth_valid:
                valid_samples.append(sample_id)
            else:
                # Record corrupted sample details
                corrupted_info = {
                    'sample_id': sample_id,
                    'rgb_path': str(rgb_path),
                    'depth_path': str(depth_path),
                    'rgb_valid': rgb_valid,
                    'depth_valid': depth_valid
                }
                corrupted_samples.append(corrupted_info)
        
        # Print corrupted samples details
        if corrupted_samples:
            print(f"\n❌ Found {len(corrupted_samples)} corrupted samples:")
            for i, info in enumerate(corrupted_samples, 1):
                print(f"  {i}. Sample: {info['sample_id']}")
                if not info['rgb_valid']:
                    print(f"     RGB: {info['rgb_path']} - FAILED")
                if not info['depth_valid']:
                    print(f"     Depth: {info['depth_path']} - FAILED")
            print(f"\n✓ Using {len(valid_samples)} valid samples.")
        else:
            print(f"✓ All {len(valid_samples)} samples are valid.")
        
        # Update sample list
        self.sample_ids = valid_samples
        self.labels_df = self.labels_df[self.labels_df['ID'].isin(valid_samples)].reset_index(drop=True)
    
    def _check_image_validity(self, image_path: Path) -> bool:
        """Check if an image file is valid and readable."""
        try:
            if not image_path.exists():
                return False
            
            # Use same loading logic as actual loading functions
            if image_path.name == "rgb.png":
                img = cv2.imread(str(image_path))
                if img is None:
                    return False
                # Test color conversion (same as actual loading)
                try:
                    cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                except cv2.error:
                    return False
            else:  # depth image
                img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
                if img is None:
                    return False
                # Test resize operation (same as actual loading)
                try:
                    cv2.resize(img, (224, 224))
                except cv2.error:
                    return False
            
            # Check if image has valid dimensions
            if img.shape[0] == 0 or img.shape[1] == 0:
                return False
            
            return True
        except:
            return False
    
    def _load_rgb(self, sample_id: str) -> np.ndarray:
        """Load RGB image for a given sample."""
        rgb_path = self.data_dir / "color" / sample_id / "rgb.png"
        rgb_image = cv2.imread(str(rgb_path))
        
        # Check if image was loaded successfully
        if rgb_image is None:
            raise ValueError(f"Failed to load RGB image: {rgb_path}")
        
        rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
        rgb_image = cv2.resize(rgb_image, (self.image_size, self.image_size))
        return rgb_image
    
    def _load_depth(self, sample_id: str) -> np.ndarray:
        """Load depth map for a given sample."""
        depth_path = self.data_dir / "depth_raw" / sample_id / "depth_raw.png"
        depth_image = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        
        # Check if image was loaded successfully
        if depth_image is None:
            raise ValueError(f"Failed to load depth image: {depth_path}")
        
        depth_image = cv2.resize(depth_image, (self.image_size, self.image_size))
        return depth_image
    
    def apply_augmentations(self, rgb: torch.Tensor, depth: torch.Tensor, height: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply data augmentation to RGB, depth, and height tensors.
        
        Args:
            rgb: RGB tensor (3, H, W)
            depth: Depth tensor (1, H, W)
            height: Height tensor (1, H, W)
            
        Returns:
            Augmented tensors
        """
        # Convert tensors to PIL Images for augmentation
        rgb_pil = transforms.ToPILImage()(rgb)
        
        # Apply augmentation to RGB
        if self.augment_transform is not None:
            rgb_pil = self.augment_transform(rgb_pil)
        
        # Convert back to tensor
        rgb_aug = transforms.ToTensor()(rgb_pil)
        
        # Apply same augmentation to depth and height
        # For simplicity, we'll apply horizontal flip if it was applied to RGB
        if torch.rand(1) < 0.5:  # Random horizontal flip
            depth = torch.flip(depth, dims=[2])
            height = torch.flip(height, dims=[2])
        
        return rgb_aug, depth, height
    
    def normalize_depth(self, depth: torch.Tensor) -> torch.Tensor:
        """
        Normalize depth values to [0, 1] range.
        
        Args:
            depth: Depth tensor
            
        Returns:
            Normalized depth tensor
        """
        depth_min = depth.min()
        depth_max = depth.max()
        if depth_max > depth_min:
            depth_norm = (depth - depth_min) / (depth_max - depth_min)
        else:
            depth_norm = torch.zeros_like(depth)
        return depth_norm


def create_dataloaders(
    data_dir: str,
    train_csv: str,
    val_csv: str = None,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    augment_train: bool = True,
    val_split: float = 0.2,
    random_seed: int = 42
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders.
    
    Args:
        data_dir: Path to dataset directory
        train_csv: Path to training CSV file
        val_csv: Path to validation CSV file (optional, if None will split train_csv)
        batch_size: Batch size for data loading
        num_workers: Number of worker processes
        image_size: Target image size
        augment_train: Whether to apply augmentation to training data
        val_split: Fraction of data to use for validation (when val_csv is None)
        random_seed: Random seed for reproducible splits
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    if val_csv is None:
        # Split the training data into train/val
        print(f"Splitting dataset: {val_split*100:.1f}% for validation, {(1-val_split)*100:.1f}% for training")
        
        # Load the full dataset to get validated samples
        full_dataset = RGBDCalorieDataset(
            data_dir=data_dir,
            csv_path=train_csv,
            image_size=image_size,
            augment=False,  # We'll handle augmentation separately
            skip_corrupted=True
        )
        
        # Split the validated sample IDs
        from sklearn.model_selection import train_test_split
        train_sample_ids, val_sample_ids = train_test_split(
            full_dataset.sample_ids, 
            test_size=val_split, 
            random_state=random_seed,
            stratify=None  # No stratification for regression
        )
        
        # Create subset datasets using validated sample IDs
        train_dataset = RGBDCalorieDataset(
            data_dir=data_dir,
            csv_path=train_csv,
            image_size=image_size,
            augment=augment_train,
            skip_corrupted=False,  # Skip validation - already done
            subset_sample_ids=train_sample_ids
        )
        
        val_dataset = RGBDCalorieDataset(
            data_dir=data_dir,
            csv_path=train_csv,
            image_size=image_size,
            augment=False,  # No augmentation for validation
            skip_corrupted=False,  # Skip validation - already done
            subset_sample_ids=val_sample_ids
        )
        
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        
    else:
        # Use separate CSV files
        train_dataset = RGBDCalorieDataset(
            data_dir=data_dir,
            csv_path=train_csv,
            image_size=image_size,
            augment=augment_train,
            skip_corrupted=True
        )
        
        val_dataset = RGBDCalorieDataset(
            data_dir=data_dir,
            csv_path=val_csv,
            image_size=image_size,
            augment=False,  # No augmentation for validation
            skip_corrupted=True
        )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )
    
    return train_loader, val_loader