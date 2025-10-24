import torch
import torch.nn as nn
import pandas as pd
import argparse
from pathlib import Path
from tqdm import tqdm
from typing import List, Tuple
import numpy as np

from data import RGBDCalorieDataset
from model import build_model


def parse_args():
    """Parse command line arguments for prediction."""
    parser = argparse.ArgumentParser(description='Predict calories from RGB-Depth images')
    
    # Model arguments
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (best.pth)')
    parser.add_argument('--architecture', type=str, default='resnet50',
                        choices=['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152',
                                'inception_v3', 'inception_v3_dual_attn', 'vgg16', 'vgg19', 'efficientnet_b0', 'efficientnet_b1'],
                        help='Model architecture (must match training)')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout rate (must match training)')
    
    # Data arguments (fixed paths for this project)
    parser.add_argument('--test_dir', type=str, default='./comp-90086-nutrition-5-k/Nutrition5K/Nutrition5K/test',
                        help='Path to test data directory')
    parser.add_argument('--image_size', type=int, default=224,
                        help='Input image size (must match training)')
    parser.add_argument('--crop_food', action='store_true',
                        help='Crop to food region based on height mask (must match training)')
    parser.add_argument('--use_normals', action='store_true',
                        help='Append surface normals computed from depth (must match training)')
    
    # Output arguments
    parser.add_argument('--output_csv', type=str, default='submission.csv',
                        help='Output CSV file path')
    
    # Device arguments
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (auto, cpu, cuda)')

    parser.add_argument('--dual_stream', action='store_true',
                    help='Use dual-stream attention network (must match training)')
    
    return parser.parse_args()


def setup_device(device_arg: str) -> torch.device:
    """Setup prediction device."""
    if device_arg == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_arg)
    
    print(f"Using device: {device}")
    return device


def load_model(checkpoint_path: str, architecture: str, dropout: float, device: torch.device, dual_stream: bool = False, use_normals: bool = False) -> nn.Module:
    """
    Load trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        architecture: Model architecture
        dropout: Dropout rate
        device: Device to load model on
        
    Returns:
        Loaded model in evaluation mode
    """
    # Create model with same architecture as training
    model = build_model(
        architecture=architecture,
        in_channels=(8 if use_normals else 5),  # RGB + Depth + Height (+ Normals)
        dropout=dropout,
        pretrained=False,
        # dual_stream=dual_stream
    )
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Move to device and set to evaluation mode
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded from: {checkpoint_path}")
    print(f"Model architecture: {architecture}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Best validation loss: {checkpoint.get('best_val_loss', 'unknown')}")
    
    return model


def create_test_dataset(test_dir: str, image_size: int, crop_food: bool = False, use_normals: bool = False) -> RGBDCalorieDataset:
    """
    Create test dataset by scanning test directory for available samples.
    
    Args:
        test_dir: Path to test data directory
        image_size: Input image size
        
    Returns:
        Test dataset
    """
    # Create a temporary CSV file with test sample IDs
    import tempfile
    import os
    
    # Get all test sample IDs from the test directory
    test_path = Path(test_dir)
    color_dir = test_path / "color"
    
    if not color_dir.exists():
        raise ValueError(f"Test color directory not found: {color_dir}")
    
    # Get all sample IDs from color directory
    sample_ids = []
    for sample_dir in color_dir.iterdir():
        if sample_dir.is_dir() and sample_dir.name.startswith('dish_'):
            sample_ids.append(sample_dir.name)
    
    sample_ids.sort()  # Sort for consistent ordering
    
    # Create temporary CSV file
    temp_csv = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False)
    temp_csv.write("ID,Value\n")
    for sample_id in sample_ids:
        temp_csv.write(f"{sample_id},0.0\n")  # Dummy values, not used for prediction
    temp_csv.close()
    
    # Create dataset using the temporary CSV
    dataset = RGBDCalorieDataset(
        data_dir=test_dir,
        csv_path=temp_csv.name,
        image_size=image_size,
        augment=False,  # No augmentation for prediction
        crop_food=crop_food,
        use_normals=use_normals
    )
    
    # Store temp file path for cleanup
    dataset._temp_csv_path = temp_csv.name
    
    return dataset


def predict(model: nn.Module, dataset: RGBDCalorieDataset, device: torch.device, 
           batch_size: int = 32) -> List[Tuple[str, float]]:
    """
    Generate predictions for test dataset.
    
    Args:
        model: Trained model
        dataset: Test dataset
        device: Device to use
        batch_size: Batch size for prediction
        
    Returns:
        List of (sample_id, predicted_calorie) tuples
    """
    from torch.utils.data import DataLoader
    
    # Create data loader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True if device.type == 'cuda' else False,
        drop_last=False
    )
    
    predictions: List[Tuple[str, float]] = []
    
    model.eval()
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Predicting"):
            images = batch["image"].to(device)
            sample_ids = batch["id"]
            
            # Forward pass
            # outputs = model(images)
            
            # # Convert predictions to CPU and extract values
            # predicted_values = outputs.squeeze(-1).cpu().tolist()
            outputs = model(images)
            outputs = torch.clamp(outputs, min=1.0)
            predicted_values = outputs.squeeze(-1).cpu().tolist()
            
            # Store predictions with sample IDs
            batch_predictions = list(zip(sample_ids, predicted_values))
            predictions.extend(batch_predictions)
    
    return predictions


def save_predictions(predictions: List[Tuple[str, float]], output_path: str):
    """
    Save predictions to CSV file.
    
    Args:
        predictions: List of (sample_id, predicted_calorie) tuples
        output_path: Output CSV file path
    """
    # Create DataFrame
    df = pd.DataFrame(predictions, columns=['ID', 'Value'])
    
    # Sort by ID for consistency
    df = df.sort_values('ID')
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    print(f"Predictions saved to: {output_path}")
    print(f"Total predictions: {len(predictions)}")
    print(f"Prediction range: {df['Value'].min():.2f} - {df['Value'].max():.2f} calories")
    print(f"Mean prediction: {df['Value'].mean():.2f} calories")


def main():
    """Main prediction function."""
    args = parse_args()
    
    # Setup device
    device = setup_device(args.device)
    
    # Load trained model
    print("Loading trained model...")
    model = load_model(args.checkpoint, args.architecture, args.dropout, device, dual_stream=args.dual_stream, use_normals=args.use_normals)
    
    # Create test dataset
    print("Loading test data...")
    test_dataset = create_test_dataset(args.test_dir, args.image_size, crop_food=args.crop_food, use_normals=args.use_normals)
    print(f"Test samples: {len(test_dataset)}")
    
    # Generate predictions
    print("Generating predictions...")
    predictions = predict(model, test_dataset, device)
    
    # Save predictions
    save_predictions(predictions, args.output_csv)
    
    # Clean up temporary file
    if hasattr(test_dataset, '_temp_csv_path'):
        import os
        os.unlink(test_dataset._temp_csv_path)
    
    print("Prediction completed successfully!")


if __name__ == "__main__":
    main()