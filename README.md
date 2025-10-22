# RGB-Depth Calorie Estimation Project

This project implements a deep learning model to estimate calories in food from RGB and depth images using the Nutrition5K dataset.

## Project Structure

```
project/
├── data.py          # Data loading and preprocessing
├── model.py         # Model architectures (ResNet, InceptionV3, VGG, EfficientNet)
├── train.py         # Training script
├── predict.py       # Prediction script
├── requirements.txt # Python dependencies
└── README.md        # This file
```

## Features

### Data Processing (data.py)
- **Multi-modal data loading**: RGB images + depth maps
- **Feature engineering**: Calculates height maps from depth information
- **Data augmentation**: Random flips, rotations, color jittering
- **Normalization**: Proper scaling for RGB, depth, and height channels
- **Channel concatenation**: Combines RGB(3) + Depth(1) + Height(1) = 5 channels

### Model Architecture (model.py)
- **Flexible architecture support**: ResNet, InceptionV3, VGG, EfficientNet
- **Multi-channel input**: Modified first layer to accept 5-channel input
- **Regression head**: Custom output layer for calorie prediction
- **Easy model switching**: Simple function calls to change architectures

### Training (train.py)
- **Complete training loop**: Forward pass, loss calculation, backpropagation
- **Validation**: Regular evaluation on validation set
- **Mixed precision**: Optional mixed precision training for efficiency
- **Checkpointing**: Saves best and latest models
- **TensorBoard logging**: Visualize training progress
- **Learning rate scheduling**: Cosine, step, or plateau scheduling

### Prediction (predict.py)
- **Model loading**: Loads trained checkpoints
- **Test data scanning**: Automatically finds all test samples in test directory
- **Batch prediction**: Efficient inference on test data
- **CSV output**: Saves predictions in required format


## Usage

### Training

**Basic training:**
```bash
python train.py
```

**Custom training:**
```bash
python train.py --architecture inception_v3 --epochs 100 --batch_size 16 --lr 5e-5
```

### Prediction

**Simple prediction (using default paths):**
```bash
python predict.py --checkpoint ./outputs/calorie_estimation/best.pth --architecture resnet50
```

**Custom prediction:**
```bash
python predict.py \
    --checkpoint ./outputs/calorie_estimation/best.pth \
    --architecture inception_v3 \
    --output_csv my_predictions.csv
```

## Supported Model Architectures

- **ResNet**: resnet18, resnet34, resnet50, resnet101, resnet152
- **InceptionV3**: inception_v3
- **VGG**: vgg11, vgg13, vgg16, vgg19
- **EfficientNet**: efficientnet_b0, efficientnet_b1, efficientnet_b2


## Output Files

### Training Outputs
- `best.pth`: Best model checkpoint
- `last.pth`: Latest model checkpoint
- `logs/`: TensorBoard log files

### Prediction Outputs
- `predictions.csv`: Predicted calorie values

## Performance Tips

1. **GPU Usage**: Use CUDA for faster training
2. **Mixed Precision**: Enable for RTX 20xx/30xx/40xx GPUs
3. **Batch Size**: Adjust based on GPU memory
4. **Data Loading**: Use multiple workers for faster data loading
5. **Architecture**: InceptionV3 often works well for food images

## Example Commands

### Quick Start
```bash
python train.py
```

### Try Different Models
```bash
python train.py --architecture inception_v3 --epochs 50
python train.py --architecture resnet18 --batch_size 16
```

### Prediction
```bash
python predict.py --checkpoint ./outputs/resnet50/best.pth --architecture resnet50
```

