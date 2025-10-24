import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler
try:
    from torch.amp import autocast
except ImportError:
    from torch.cuda.amp import autocast
from torch.utils.tensorboard import SummaryWriter
import argparse
import os
from pathlib import Path
from tqdm import tqdm
import numpy as np
from typing import Dict, Any, Tuple

from data import create_dataloaders
from model import build_model, get_model_info


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train RGB-Depth Calorie Estimation Model')
    
    # Essential arguments only
    parser.add_argument('--architecture', type=str, default='resnet50',
                        choices=['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152',
                                'inception_v3', 'inception_v3_dual_attn', 'vgg16', 'vgg19', 'efficientnet_b0', 'efficientnet_b1'],
                        help='Model architecture')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    
    # Optional output directory
    parser.add_argument('--output_dir', type=str, default='./experiments',
                        help='Output directory for checkpoints')
    
    parser.add_argument('--dual_stream', action='store_true',
                    help='Use dual-stream attention network')

    
    parser.add_argument('--no_val', action='store_true',
                        help='Use all data for training without validation split')

  
    parser.add_argument('--crop_food', action='store_true',
                        help='Crop to food region based on height mask')
    parser.add_argument('--use_normals', action='store_true',
                        help='Append surface normals (3ch) computed from depth')
    parser.add_argument('--log_target', action='store_true',
                        help='Train with log1p(target) using MSE; expm1 on prediction for reporting')
    
    return parser.parse_args()




def evaluate(model: nn.Module, val_loader, device: torch.device, criterion: nn.Module, log_target: bool = False) -> Tuple[float, float]:
    """
    Evaluate the model on validation set.
    
    Args:
        model: PyTorch model
        val_loader: Validation data loader
        device: Device to use
        criterion: Loss function
        
    Returns:
        Tuple of (validation_loss, validation_mae)
    """
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    num_samples = 0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation", leave=False):
            images = batch["image"].to(device)
            targets = batch["target"].to(device).unsqueeze(1)
            
            # Forward pass
            # optional log1p transformation of target
            if log_target:
                targets_t = torch.log1p(targets)
            else:
                targets_t = targets
            outputs = model(images)
            loss = criterion(outputs, targets_t)
            
            # Calculate MAE
            if log_target:
                pred_orig = torch.expm1(outputs)
                mae = torch.mean(torch.abs(pred_orig - targets))
            else:
                mae = torch.mean(torch.abs(outputs - targets))
            
            total_loss += loss.item() * images.size(0)
            total_mae += mae.item() * images.size(0)
            num_samples += images.size(0)
    
    avg_loss = total_loss / num_samples
    avg_mae = total_mae / num_samples
    
    return avg_loss, avg_mae


def train_epoch(model: nn.Module, train_loader, device: torch.device, optimizer: optim.Optimizer, 
                criterion: nn.Module, scaler: GradScaler = None, log_target: bool = False) -> Tuple[float, float]:
    """
    Train the model for one epoch.
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        device: Device to use
        optimizer: Optimizer
        criterion: Loss function
        scaler: Mixed precision scaler
        
    Returns:
        Tuple of (average_loss, average_mae)
    """
    model.train()
    total_loss = 0.0
    total_mae = 0.0
    num_samples = 0

    progress = tqdm(train_loader, desc="Training")

    for step, batch in enumerate(progress, start=1):
        images = batch["image"].to(device)
        targets = batch["target"].to(device).unsqueeze(1)

        optimizer.zero_grad(set_to_none=True)

        # Prepare targets (optionally log1p-transformed for training)
        targets_t = torch.log1p(targets) if log_target else targets

        # Forward pass with mixed precision if enabled
        if scaler is not None:
            try:
                # Try new API first
                with autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, targets_t)
            except TypeError:
                # Fallback to old API
                with autocast():
                    outputs = model(images)
                    loss = criterion(outputs, targets_t)
            
            # Backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets_t)
            
            # Backward pass
            loss.backward()
            optimizer.step()
        
        # Calculate MAE
        # use original scale MAE (log_target training needs inverse transform)
        if log_target:
            pred_orig = torch.expm1(outputs)
            mae = torch.mean(torch.abs(pred_orig - targets))
        else:
            mae = torch.mean(torch.abs(outputs - targets))
        
        total_loss += loss.item() * images.size(0)
        total_mae += mae.item() * images.size(0)
        num_samples += images.size(0)
        
        # Update progress bar
        progress.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'MAE': f'{mae.item():.4f}'
        })
    
    avg_loss = total_loss / num_samples
    avg_mae = total_mae / num_samples
    
    return avg_loss, avg_mae


def save_checkpoint(model: nn.Module, optimizer: optim.Optimizer, scheduler: optim.lr_scheduler._LRScheduler,
                   epoch: int, best_val_loss: float, output_dir: Path, is_best: bool = False):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_loss': best_val_loss,
    }
    
    # Save latest checkpoint
    torch.save(checkpoint, output_dir / "last.pth")
    
    # Save best checkpoint
    if is_best:
        torch.save(checkpoint, output_dir / "best.pth")




def main():
    """Main training function."""
    args = parse_args()
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data paths relative to current directory
    data_dir = './comp-90086-nutrition-5-k/Nutrition5K/Nutrition5K/train'
    train_csv = './comp-90086-nutrition-5-k/Nutrition5K/Nutrition5K/nutrition5k_train.csv'
    
    # Create output directory
    output_dir = Path(args.output_dir) / args.architecture
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    writer = SummaryWriter(output_dir / "logs")
    
    # Create data loaders
    print("Loading data...")
    train_loader, val_loader = create_dataloaders(
        data_dir=data_dir,
        train_csv=train_csv,
        val_csv=None,  # Will split train_csv automatically
        batch_size=args.batch_size,
        num_workers=4,
        image_size=224,
        augment_train=True,
        val_split=0.2,  # 20% for validation
        random_seed=73,
        use_all_for_train=args.no_val,  # training with full data
        crop_food=args.crop_food,
        use_normals=args.use_normals
    )
    
    # Create model
    print(f"Creating {args.architecture} model...")
    in_channels = 8 if args.use_normals else 5
    model = build_model(
        architecture=args.architecture,
        in_channels=in_channels,  # RGB + Depth + Height (+ Normals)
        dropout=0.6,
        pretrained=False
        # dual_stream=args.dual_stream
    )
    model = model.to(device)
    
    # Print model info
    model_info = get_model_info(model)
    print(f"Model parameters: {model_info['trainable_parameters']:,}")
    print(f"Model size: {model_info['model_size_mb']:.2f} MB")
    
    # Create optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    # scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr*0.1 )# e.g. 1e-4 → 1e-5)
    
    # Create loss function
    criterion = nn.MSELoss()
    # criterion = nn.MSLELoss()
    
    # Setup mixed precision
    scaler = GradScaler() if device.type == 'cuda' else None
    
    # Initialize training variables
    best_val_loss = float('inf')
    training_history = {
        'epoch': [],
        'train_loss': [],
        'val_loss': [],
        'train_mae': [],
        'val_mae': [],
        'learning_rate': []
    }
    training_completed = False
    
    # Training loop
    print("Starting training...")
    try:
        for epoch in range(1, args.epochs + 1):
            print(f"\nEpoch {epoch}/{args.epochs}")
            
            # Train for one epoch
            train_loss, train_mae = train_epoch(model, train_loader, device, optimizer, criterion, scaler, log_target=args.log_target)
        
            # Update learning rate
            scheduler.step()
            
            if val_loader is not None:
                # with validation set: normal evaluation
                val_loss, val_mae = evaluate(model, val_loader, device, criterion, log_target=args.log_target)
                
                # Store training history
                training_history['epoch'].append(epoch)
                training_history['train_loss'].append(train_loss)
                training_history['val_loss'].append(val_loss)
                training_history['train_mae'].append(train_mae)
                training_history['val_mae'].append(val_mae)
                training_history['learning_rate'].append(optimizer.param_groups[0]['lr'])
                
                # Log metrics
                writer.add_scalar('Loss/Train', train_loss, epoch)
                writer.add_scalar('Loss/Validation', val_loss, epoch)
                writer.add_scalar('MAE/Train', train_mae, epoch)
                writer.add_scalar('MAE/Validation', val_mae, epoch)
                writer.add_scalar('Learning_Rate', optimizer.param_groups[0]['lr'], epoch)
                
                # Print epoch results
                print(f"Train Loss: {train_loss:.4f}, Train MAE: {train_mae:.4f}")
                print(f"Val Loss: {val_loss:.4f}, Val MAE: {val_mae:.4f}")
                print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
                
                # Save checkpoint
                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss
                    print(f"New best validation loss: {best_val_loss:.4f}")
                
                save_checkpoint(model, optimizer, scheduler, epoch, best_val_loss, output_dir, is_best)
            else:
                # without validation set: only record training metrics
                training_history['epoch'].append(epoch)
                training_history['train_loss'].append(train_loss)
                training_history['val_loss'].append(None)
                training_history['train_mae'].append(train_mae)
                training_history['val_mae'].append(None)
                training_history['learning_rate'].append(optimizer.param_groups[0]['lr'])
                
                # Log metrics
                writer.add_scalar('Loss/Train', train_loss, epoch)
                writer.add_scalar('MAE/Train', train_mae, epoch)
                writer.add_scalar('Learning_Rate', optimizer.param_groups[0]['lr'], epoch)
                
                # Print epoch results
                print(f"Train Loss: {train_loss:.4f}, Train MAE: {train_mae:.4f}")
                print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
                
                # save last checkpoint, the last epoch is also saved as best
                is_best = (epoch == args.epochs)
                save_checkpoint(model, optimizer, scheduler, epoch, train_loss, output_dir, is_best)
            
            # Save training history every epoch (for interrupted training recovery)
            import json
            with open(output_dir / "training_history.json", 'w') as f:
                json.dump(training_history, f, indent=2)
    
    except KeyboardInterrupt:
        print("\nTraining interrupted by user!")
        print(f"Training stopped at epoch {len(training_history['epoch'])}")
        print(f"Best validation loss so far: {best_val_loss:.4f}")
        writer.close()
        return
    
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        print(f"Training stopped at epoch {len(training_history['epoch'])}")
        print(f"Best validation loss so far: {best_val_loss:.4f}")
        writer.close()
        return
    
    # Mark training as completed
    training_completed = True
    
    # Save final training history and config (only if training completed normally)
    import json
    with open(output_dir / "training_history.json", 'w') as f:
        json.dump(training_history, f, indent=2)
    
    # Save training configuration (only if training completed normally)
    import math
   
    safe_best_val = None if (not isinstance(best_val_loss, (int, float)) or not math.isfinite(best_val_loss)) else best_val_loss
    config = {
        'architecture': args.architecture,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'val_split': 0.0 if args.no_val else 0.2,
        'random_seed': 42,
        'best_val_loss': safe_best_val,
        'total_samples': len(train_loader.dataset) + (len(val_loader.dataset) if val_loader else 0),
        'train_samples': len(train_loader.dataset),
        'val_samples': len(val_loader.dataset) if val_loader else 0,
        'training_completed': training_completed,
        'no_validation': args.no_val
    }
    with open(output_dir / "training_config.json", 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\nTraining completed! Best validation loss: {best_val_loss:.4f}")
    print(f"All training data saved to: {output_dir}")
    writer.close()


if __name__ == "__main__":
    main()