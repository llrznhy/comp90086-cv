import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, Any

class Identity(nn.Module):
    def forward(self, x):
        return x

def _make_first_conv(original_conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    """
    Modify the first convolutional layer to accept different number of input channels.
    
    Args:
        original_conv: Original first convolutional layer
        in_channels: Desired number of input channels
        
    Returns:
        Modified convolutional layer
    """
    return nn.Conv2d(
        in_channels=in_channels,
        out_channels=original_conv.out_channels,
        kernel_size=original_conv.kernel_size,
        stride=original_conv.stride,
        padding=original_conv.padding,
        bias=original_conv.bias is not None
    )


def build_resnet(arch: str, in_channels: int = 5, dropout: float = 0.5) -> nn.Module:
    """
    Build a ResNet model modified for multi-channel input and regression output.
    
    Args:
        arch: ResNet architecture ('resnet18', 'resnet34', 'resnet50', etc.)
        in_channels: Number of input channels (5 for RGB+Depth+Height)
        dropout: Dropout rate for the regression head
        
    Returns:
        Modified ResNet model
    """
    # Get the model constructor
    constructor = getattr(models, arch)
    model = constructor(weights=None)
    
    # Modify the first convolutional layer to accept multi-channel input
    model.conv1 = _make_first_conv(model.conv1, in_channels)
    
    # Get the number of input features for the final layer
    in_features = model.fc.in_features
    
    # Replace the final layer with a regression head
    model.fc = nn.Sequential(
        nn.Linear(in_features, in_features // 2),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(in_features // 2, 1),  # Single output for calorie prediction
        nn.Softplus() # ensure the output is positive
    )
    
    return model


def build_inceptionv3(in_channels: int = 5, dropout: float = 0.5) -> nn.Module:
    """
    Build an InceptionV3 model modified for multi-channel input and regression output.
    
    Args:
        in_channels: Number of input channels (5 for RGB+Depth+Height)
        dropout: Dropout rate for the regression head
        
    Returns:
        Modified InceptionV3 model
    """
    model = models.inception_v3(weights=None, aux_logits=False)
    
    # Modify the first convolutional block: Conv2d_1a_3x3 is BasicConv2d, need to replace inner conv
    try:
        first = model.Conv2d_1a_3x3.conv  # type: ignore[attr-defined]
        model.Conv2d_1a_3x3.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=first.out_channels,
            kernel_size=first.kernel_size,
            stride=first.stride,
            padding=first.padding,
            bias=first.bias is not None
        )
        # init
        nn.init.kaiming_normal_(model.Conv2d_1a_3x3.conv.weight, mode='fan_out', nonlinearity='relu')
    except AttributeError:
        # compatible with different torchvision versions, raise a more specific error if structure is different
        raise RuntimeError("Unexpected InceptionV3 first block type; expected BasicConv2d with '.conv'.")
    
    # Get the number of input features for the final layer
    in_features = model.fc.in_features
    
    # Replace the final layer with a regression head
    model.fc = nn.Sequential(
        nn.Linear(in_features, in_features // 2),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(in_features // 2, 1)  # Single output for calorie prediction
    )
    
    return model

def _build_inception_vec_backbone(in_channels: int) -> tuple[nn.Module, int]:
    # vector-level feature extractor based on InceptionV3 (no classifier head)
    model = models.inception_v3(weights=None, aux_logits=False)
    # 修改首层：BasicConv2d.conv
    first = model.Conv2d_1a_3x3.conv  # type: ignore[attr-defined]
    model.Conv2d_1a_3x3.conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=first.out_channels,
        kernel_size=first.kernel_size,
        stride=first.stride,
        padding=first.padding,
        bias=first.bias is not None
    )
    nn.init.kaiming_normal_(model.Conv2d_1a_3x3.conv.weight, mode='fan_out', nonlinearity='relu')

    # record classifier input dimension, and remove fc to get global vector
    feat_dim = model.fc.in_features
    model.fc = Identity()
    return model, feat_dim


class DepthCNN(nn.Module):
    # lightweight CNN, map depth branch (2 or more channels) to vector
    def __init__(self, in_ch: int = 2, out_ch: int = 256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),

            nn.Conv2d(128, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        vec = self.pool(feat).flatten(1)  # (B, out_ch)
        return vec


class DualStreamInceptionAttention(nn.Module):
    """
    RGB: InceptionV3(backbone, no-fc) → r ∈ R^C
    Depth: small CNN → d ∈ R^D
    Attention: a = sigmoid(W d) ∈ (0,1)^C; r_att = a ⊙ r
    Regress: concat[r_att, d] → head → y_hat (Softplus)
    """
    def __init__(self, rgb_in_channels: int = 3, depth_in_channels: int = 2, dropout: float = 0.5):
        super().__init__()
        self.rgb_backbone, rgb_dim = _build_inception_vec_backbone(rgb_in_channels)
        self.depth_stream = DepthCNN(in_ch=depth_in_channels, out_ch=256)
        self.att_fc = nn.Sequential(
            nn.Linear(256, rgb_dim),
            nn.Sigmoid()
        )
        fused_dim = rgb_dim + 256
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fused_dim, fused_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fused_dim // 2, 1),
            nn.Softplus()  # output non-negative
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb = x[:, :3, :, :]
        dh  = x[:, 3:, :, :]  # depth+height (if using normals, more channels will be included, the build function will pass in)
        r_vec = self.rgb_backbone(rgb)         # (B, C)
        d_vec = self.depth_stream(dh)          # (B, 256)
        a = self.att_fc(d_vec)                 # (B, C) in (0,1)
        r_att = r_vec * a
        fused = torch.cat([r_att, d_vec], dim=1)
        return self.head(fused)


def build_inception_dual_attn(in_channels: int = 5, dropout: float = 0.5) -> nn.Module:
    # split input into 3 + (in_channels-3)
    depth_in = max(1, in_channels - 3)
    return DualStreamInceptionAttention(rgb_in_channels=3, depth_in_channels=depth_in, dropout=dropout)


def build_vgg(arch: str, in_channels: int = 5, dropout: float = 0.5) -> nn.Module:
    """
    Build a VGG model modified for multi-channel input and regression output.
    
    Args:
        arch: VGG architecture ('vgg11', 'vgg13', 'vgg16', 'vgg19', etc.)
        in_channels: Number of input channels (5 for RGB+Depth+Height)
        dropout: Dropout rate for the regression head
        
    Returns:
        Modified VGG model
    """
    constructor = getattr(models, arch)
    model = constructor(weights=None)
    
    # Modify the first convolutional layer
    model.features[0] = _make_first_conv(model.features[0], in_channels)
    
    # Get the number of input features for the classifier
    in_features = model.classifier[0].in_features
    
    # Replace the classifier with a regression head
    model.classifier = nn.Sequential(
        nn.Linear(in_features, in_features // 2),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(in_features // 2, 1)  # Single output for calorie prediction
    )
    
    return model


def build_efficientnet(arch: str, in_channels: int = 5, dropout: float = 0.5) -> nn.Module:
    """
    Build an EfficientNet model modified for multi-channel input and regression output.
    
    Args:
        arch: EfficientNet architecture ('efficientnet_b0', 'efficientnet_b1', etc.)
        in_channels: Number of input channels (5 for RGB+Depth+Height)
        dropout: Dropout rate for the regression head
        
    Returns:
        Modified EfficientNet model
    """
    try:
        import torchvision.models as models
        constructor = getattr(models, arch)
        model = constructor(weights=None)
        
        # Modify the first convolutional layer
        model.features[0][0] = _make_first_conv(model.features[0][0], in_channels)
        
        # Get the number of input features for the classifier
        in_features = model.classifier[1].in_features
        
        # Replace the classifier with a regression head
        model.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, in_features // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(in_features // 2, 1)  # Single output for calorie prediction
        )
        
        return model
    except AttributeError:
        raise ValueError(f"EfficientNet architecture '{arch}' not found. Available: efficientnet_b0, efficientnet_b1, etc.")


def build_model(
    architecture: str,
    in_channels: int = 5,
    dropout: float = 0.5,
    pretrained: bool = False
) -> nn.Module:
    """
    Build a model with the specified architecture.
    
    Args:
        architecture: Model architecture ('resnet18', 'inception_v3', 'vgg16', etc.)
        in_channels: Number of input channels (5 for RGB+Depth+Height)
        dropout: Dropout rate for the regression head
        pretrained: Whether to use pretrained weights (not supported for multi-channel input)
        
    Returns:
        Configured model
    """
    if pretrained and in_channels != 3:
        print("Warning: Pretrained weights not available for multi-channel input. Using random initialization.")
    
    # Map architecture names to builder functions
    builders = {
        'resnet18': lambda: build_resnet('resnet18', in_channels, dropout),
        'resnet34': lambda: build_resnet('resnet34', in_channels, dropout),
        'resnet50': lambda: build_resnet('resnet50', in_channels, dropout),
        'resnet101': lambda: build_resnet('resnet101', in_channels, dropout),
        'resnet152': lambda: build_resnet('resnet152', in_channels, dropout),
        'inception_v3': lambda: build_inceptionv3(in_channels, dropout),
        'inception_v3_dual_attn': lambda: build_inception_dual_attn(in_channels, dropout),
        'vgg11': lambda: build_vgg('vgg11', in_channels, dropout),
        'vgg13': lambda: build_vgg('vgg13', in_channels, dropout),
        'vgg16': lambda: build_vgg('vgg16', in_channels, dropout),
        'vgg19': lambda: build_vgg('vgg19', in_channels, dropout),
        'efficientnet_b0': lambda: build_efficientnet('efficientnet_b0', in_channels, dropout),
        'efficientnet_b1': lambda: build_efficientnet('efficientnet_b1', in_channels, dropout),
        'efficientnet_b2': lambda: build_efficientnet('efficientnet_b2', in_channels, dropout),
    }
    
    if architecture not in builders:
        available_archs = list(builders.keys())
        raise ValueError(f"Architecture '{architecture}' not supported. Available: {available_archs}")
    
    model = builders[architecture]()
    
    # Initialize weights for the modified first layer
    if hasattr(model, 'conv1'):
        nn.init.kaiming_normal_(model.conv1.weight, mode='fan_out', nonlinearity='relu')
    elif hasattr(model, 'Conv2d_1a_3x3'):
        first_block = getattr(model, 'Conv2d_1a_3x3')
        # InceptionV3 first block is usually BasicConv2d with inner .conv
        if hasattr(first_block, 'conv') and hasattr(first_block.conv, 'weight'):
            nn.init.kaiming_normal_(first_block.conv.weight, mode='fan_out', nonlinearity='relu')
        elif hasattr(first_block, 'weight'):
            nn.init.kaiming_normal_(first_block.weight, mode='fan_out', nonlinearity='relu')
    elif hasattr(model, 'features') and len(model.features) > 0:
        if hasattr(model.features[0], 'weight'):
            nn.init.kaiming_normal_(model.features[0].weight, mode='fan_out', nonlinearity='relu')
        elif hasattr(model.features[0][0], 'weight'):
            nn.init.kaiming_normal_(model.features[0][0].weight, mode='fan_out', nonlinearity='relu')
    
    return model


def count_parameters(model: nn.Module) -> int:
    """
    Count the number of trainable parameters in the model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_info(model: nn.Module) -> Dict[str, Any]:
    """
    Get information about the model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary containing model information
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = count_parameters(model)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_size_mb': total_params * 4 / (1024 * 1024),  # Assuming float32
    }

