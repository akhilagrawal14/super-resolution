"""
Loss Functions for Super-Resolution Training

This module implements loss functions including perceptual loss (VGG-based)
and adversarial loss (GAN loss).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Optional, Dict


class VGGFeatureExtractor(nn.Module):
    """
    Extract features from a pre-trained VGG network.
    
    Used for perceptual loss calculation.
    """
    
    def __init__(
        self,
        vgg_type: str = 'vgg19',
        layer_name: str = 'conv4_3',
        use_bn: bool = False
    ):
        """
        Initialize VGG feature extractor.
        
        Args:
            vgg_type: VGG architecture ('vgg16' or 'vgg19')
            layer_name: Layer to extract features from
                       Options: 'conv1_2', 'conv2_2', 'conv3_3', 'conv4_3', 'conv5_3'
            use_bn: Whether to use batch normalization (False for VGG)
        """
        super(VGGFeatureExtractor, self).__init__()
        
        # Load pre-trained VGG
        try:
            # Try new API (torchvision >= 0.13)
            if vgg_type == 'vgg16':
                vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
            elif vgg_type == 'vgg19':
                vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
            else:
                raise ValueError(f"Unknown VGG type: {vgg_type}")
        except AttributeError:
            # Fallback to old API (torchvision < 0.13)
            if vgg_type == 'vgg16':
                vgg = models.vgg16(pretrained=True)
            elif vgg_type == 'vgg19':
                vgg = models.vgg19(pretrained=True)
            else:
                raise ValueError(f"Unknown VGG type: {vgg_type}")
        
        # Extract features up to specified layer
        features = list(vgg.features)
        
        # Map layer names to indices
        layer_map = {
            'conv1_2': 4,
            'conv2_2': 9,
            'conv3_3': 16 if vgg_type == 'vgg16' else 18,
            'conv4_3': 23 if vgg_type == 'vgg16' else 27,
            'conv5_3': 29 if vgg_type == 'vgg16' else 36,
        }
        
        if layer_name not in layer_map:
            raise ValueError(f"Unknown layer name: {layer_name}. Options: {list(layer_map.keys())}")
        
        layer_idx = layer_map[layer_name]
        
        # Create feature extractor
        self.features = nn.Sequential(*features[:layer_idx + 1])
        
        # Freeze VGG parameters
        for param in self.features.parameters():
            param.requires_grad = False
        
        # VGG expects normalized input (ImageNet normalization)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from input image.
        
        Args:
            x: Input image tensor (B, 3, H, W) in range [0, 1]
            
        Returns:
            Feature tensor
        """
        # Normalize to ImageNet statistics
        x = (x - self.mean) / self.std
        
        # Extract features
        features = self.features(x)
        
        return features


class PerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG features.
    
    Compares features extracted from a pre-trained VGG network
    instead of pixel-wise comparison.
    """
    
    def __init__(
        self,
        vgg_type: str = 'vgg19',
        layer_name: str = 'conv4_3',
        loss_type: str = 'l1',
        normalize_features: bool = True
    ):
        """
        Initialize perceptual loss.
        
        Args:
            vgg_type: VGG architecture ('vgg16' or 'vgg19')
            layer_name: Layer to extract features from
            loss_type: Loss type ('l1' or 'l2')
            normalize_features: Whether to normalize features
        """
        super(PerceptualLoss, self).__init__()
        
        self.vgg_extractor = VGGFeatureExtractor(vgg_type, layer_name)
        self.loss_type = loss_type
        self.normalize_features = normalize_features
        
        if loss_type == 'l1':
            self.criterion = nn.L1Loss()
        elif loss_type == 'l2':
            self.criterion = nn.MSELoss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(self, sr_image: torch.Tensor, hr_image: torch.Tensor) -> torch.Tensor:
        """
        Calculate perceptual loss.
        
        Args:
            sr_image: Super-resolved image (B, 3, H, W) in range [0, 1]
            hr_image: High-resolution target image (B, 3, H, W) in range [0, 1]
            
        Returns:
            Perceptual loss value
        """
        # Extract features
        sr_features = self.vgg_extractor(sr_image)
        hr_features = self.vgg_extractor(hr_image)
        
        # Normalize features if requested
        if self.normalize_features:
            sr_features = F.normalize(sr_features, p=2, dim=1)
            hr_features = F.normalize(hr_features, p=2, dim=1)
        
        # Calculate loss
        loss = self.criterion(sr_features, hr_features)
        
        return loss


class AdversarialLoss(nn.Module):
    """
    Adversarial loss for GAN training.
    
    Includes separate losses for generator and discriminator.
    """
    
    def __init__(
        self,
        loss_type: str = 'bce',
        label_smoothing: float = 0.0,
        target_real: float = 1.0,
        target_fake: float = 0.0
    ):
        """
        Initialize adversarial loss.
        
        Args:
            loss_type: Loss type ('bce', 'mse', 'hinge')
            label_smoothing: Label smoothing factor (0.0 to 1.0)
            target_real: Target value for real images
            target_fake: Target value for fake images
        """
        super(AdversarialLoss, self).__init__()
        
        self.loss_type = loss_type
        self.label_smoothing = label_smoothing
        self.target_real = target_real
        self.target_fake = target_fake
        
        if loss_type == 'bce':
            self.criterion = nn.BCEWithLogitsLoss()
        elif loss_type == 'mse':
            self.criterion = nn.MSELoss()
        elif loss_type == 'hinge':
            # Hinge loss doesn't use a criterion, implemented in forward
            self.criterion = None
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward_generator(self, discriminator_output: torch.Tensor) -> torch.Tensor:
        """
        Calculate generator adversarial loss.
        
        Generator wants discriminator to output "real" (1.0).
        
        Args:
            discriminator_output: Discriminator output (B, 1) - probability or logits
            
        Returns:
            Generator adversarial loss
        """
        batch_size = discriminator_output.size(0)
        
        # Target: all real (1.0)
        target = torch.ones_like(discriminator_output) * self.target_real
        
        # Apply label smoothing
        if self.label_smoothing > 0.0:
            target = target * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        if self.loss_type == 'bce':
            # BCE loss
            loss = F.binary_cross_entropy(discriminator_output, target)
        elif self.loss_type == 'mse':
            # MSE loss (LSGAN)
            loss = self.criterion(discriminator_output, target)
        elif self.loss_type == 'hinge':
            # Hinge loss: -min(0, D(G(x)) - 1)
            loss = -torch.mean(torch.clamp(discriminator_output - 1.0, max=0.0))
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        return loss
    
    def forward_discriminator(
        self,
        real_output: torch.Tensor,
        fake_output: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate discriminator adversarial loss.
        
        Discriminator wants to classify real as real and fake as fake.
        
        Args:
            real_output: Discriminator output for real images (B, 1)
            fake_output: Discriminator output for fake images (B, 1)
            
        Returns:
            Discriminator adversarial loss
        """
        batch_size = real_output.size(0)
        
        # Targets
        real_target = torch.ones_like(real_output) * self.target_real
        fake_target = torch.ones_like(fake_output) * self.target_fake
        
        # Apply label smoothing
        if self.label_smoothing > 0.0:
            real_target = real_target * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            fake_target = fake_target * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        if self.loss_type == 'bce':
            # BCE loss for both real and fake
            loss_real = F.binary_cross_entropy(real_output, real_target)
            loss_fake = F.binary_cross_entropy(fake_output, fake_target)
            loss = (loss_real + loss_fake) / 2.0
        elif self.loss_type == 'mse':
            # MSE loss (LSGAN)
            loss_real = self.criterion(real_output, real_target)
            loss_fake = self.criterion(fake_output, fake_target)
            loss = (loss_real + loss_fake) / 2.0
        elif self.loss_type == 'hinge':
            # Hinge loss: max(0, 1 - D(real)) + max(0, 1 + D(fake))
            loss_real = torch.mean(torch.clamp(1.0 - real_output, min=0.0))
            loss_fake = torch.mean(torch.clamp(1.0 + fake_output, min=0.0))
            loss = (loss_real + loss_fake) / 2.0
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        return loss


class PixelLoss(nn.Module):
    """
    Pixel-wise loss (L1 or L2).
    
    Optional loss for pixel-level accuracy.
    """
    
    def __init__(self, loss_type: str = 'l1'):
        """
        Initialize pixel loss.
        
        Args:
            loss_type: Loss type ('l1' or 'l2')
        """
        super(PixelLoss, self).__init__()
        
        if loss_type == 'l1':
            self.criterion = nn.L1Loss()
        elif loss_type == 'l2':
            self.criterion = nn.MSELoss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(self, sr_image: torch.Tensor, hr_image: torch.Tensor) -> torch.Tensor:
        """
        Calculate pixel loss.
        
        Args:
            sr_image: Super-resolved image (B, 3, H, W)
            hr_image: High-resolution target image (B, 3, H, W)
            
        Returns:
            Pixel loss value
        """
        return self.criterion(sr_image, hr_image)


class TotalLoss(nn.Module):
    """
    Total loss combining perceptual and adversarial losses.
    
    Formula: L_total = L_perceptual + lambda * L_adversarial
    """
    
    def __init__(
        self,
        perceptual_weight: float = 1.0,
        adversarial_weight: float = 0.001,
        pixel_weight: float = 0.0,
        perceptual_config: Optional[Dict] = None,
        adversarial_config: Optional[Dict] = None,
        pixel_config: Optional[Dict] = None
    ):
        """
        Initialize total loss.
        
        Args:
            perceptual_weight: Weight for perceptual loss
            adversarial_weight: Weight for adversarial loss (lambda)
            pixel_weight: Weight for pixel loss (optional)
            perceptual_config: Configuration for perceptual loss
            adversarial_config: Configuration for adversarial loss
            pixel_config: Configuration for pixel loss
        """
        super(TotalLoss, self).__init__()
        
        self.perceptual_weight = perceptual_weight
        self.adversarial_weight = adversarial_weight
        self.pixel_weight = pixel_weight
        
        # Initialize perceptual loss
        if perceptual_config is None:
            perceptual_config = {}
        # Filter supported parameters
        perceptual_supported = {'vgg_type', 'layer_name', 'loss_type', 'normalize_features'}
        perceptual_config_filtered = {k: v for k, v in perceptual_config.items() if k in perceptual_supported}
        self.perceptual_loss = PerceptualLoss(**perceptual_config_filtered)
        
        # Initialize adversarial loss
        if adversarial_config is None:
            adversarial_config = {}
        # Filter supported parameters
        adversarial_supported = {'loss_type', 'label_smoothing', 'target_real', 'target_fake'}
        adversarial_config_filtered = {k: v for k, v in adversarial_config.items() if k in adversarial_supported}
        self.adversarial_loss = AdversarialLoss(**adversarial_config_filtered)
        
        # Initialize pixel loss (optional)
        if pixel_weight > 0.0:
            if pixel_config is None:
                pixel_config = {}
            # Filter supported parameters
            pixel_supported = {'loss_type'}
            pixel_config_filtered = {k: v for k, v in pixel_config.items() if k in pixel_supported}
            self.pixel_loss = PixelLoss(**pixel_config_filtered)
        else:
            self.pixel_loss = None
    
    def forward_generator(
        self,
        sr_image: torch.Tensor,
        hr_image: torch.Tensor,
        discriminator_output: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Calculate total generator loss.
        
        Args:
            sr_image: Super-resolved image (B, 3, H, W)
            hr_image: High-resolution target image (B, 3, H, W)
            discriminator_output: Discriminator output for SR image (B, 1)
            
        Returns:
            Dictionary with individual losses and total loss
        """
        losses = {}
        
        # Perceptual loss
        loss_perceptual = self.perceptual_loss(sr_image, hr_image)
        losses['perceptual'] = loss_perceptual
        
        # Adversarial loss
        loss_adversarial = self.adversarial_loss.forward_generator(discriminator_output)
        losses['adversarial'] = loss_adversarial
        
        # Pixel loss (optional)
        if self.pixel_weight > 0.0 and self.pixel_loss is not None:
            loss_pixel = self.pixel_loss(sr_image, hr_image)
            losses['pixel'] = loss_pixel
        else:
            losses['pixel'] = torch.tensor(0.0, device=sr_image.device)
        
        # Total loss
        total_loss = (
            self.perceptual_weight * loss_perceptual +
            self.adversarial_weight * loss_adversarial +
            self.pixel_weight * losses['pixel']
        )
        losses['total'] = total_loss
        
        return losses
    
    def forward_discriminator(
        self,
        real_output: torch.Tensor,
        fake_output: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Calculate total discriminator loss.
        
        Args:
            real_output: Discriminator output for real images (B, 1)
            fake_output: Discriminator output for fake images (B, 1)
            
        Returns:
            Dictionary with discriminator loss
        """
        loss_adversarial = self.adversarial_loss.forward_discriminator(real_output, fake_output)
        
        return {
            'adversarial': loss_adversarial,
            'total': loss_adversarial
        }

