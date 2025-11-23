"""
Training Module

This module implements the main training loop for super-resolution model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Optional, List
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("[WARNING] wandb not available. W&B logging will be disabled.")

from src.models import Generator, Discriminator, TotalLoss
from src.training.validator import Validator
from src.training.utils import (
    setup_device,
    create_optimizer,
    create_scheduler,
    get_lr,
    save_checkpoint,
    load_checkpoint
)
from src.training.debug import (
    check_losses_for_nan_inf,
    check_gradient_norms,
    apply_gradient_clipping
)
from src.utils.metrics import tensor_to_image


class Trainer:
    """
    Trainer for super-resolution model.
    """
    
    def __init__(
        self,
        generator: Generator,
        discriminator: Discriminator,
        total_loss: TotalLoss,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict,
        device: torch.device
    ):
        """
        Initialize trainer.
        
        Args:
            generator: Generator model
            discriminator: Discriminator model
            total_loss: Total loss function
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Training configuration
            device: Device to train on
        """
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)
        self.total_loss = total_loss.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Training parameters
        train_config = config.get('training', {})
        self.num_epochs = train_config.get('num_epochs', 100)
        self.save_interval = train_config.get('save_interval', 10)
        self.val_interval = train_config.get('val_interval', 5)
        self.log_interval = train_config.get('log_interval', 100)
        self.save_best = train_config.get('save_best', True)
        
        # Checkpoint directory
        checkpoint_dir = train_config.get('checkpoint_dir', 'checkpoints')
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Create optimizers
        gen_config = train_config.get('generator', {})
        disc_config = train_config.get('discriminator', {})
        
        self.optimizer_g = create_optimizer(self.generator, gen_config, 'Generator Optimizer')
        self.optimizer_d = create_optimizer(self.discriminator, disc_config, 'Discriminator Optimizer')
        
        # Create schedulers
        scheduler_config = train_config.get('scheduler', {})
        self.scheduler_g = create_scheduler(self.optimizer_g, scheduler_config, self.num_epochs)
        self.scheduler_d = create_scheduler(self.optimizer_d, scheduler_config, self.num_epochs)
        
        # Initialize validator
        val_save_dir = train_config.get('val_save_dir', 'validation_output')
        val_save_images = train_config.get('val_save_images', True)
        val_num_samples = train_config.get('val_num_samples', 5)
        
        self.validator = Validator(
            generator=self.generator,
            val_loader=self.val_loader,
            device=self.device,
            save_dir=val_save_dir,
            save_images=val_save_images,
            num_samples=val_num_samples
        )
        
        # Training state
        self.start_epoch = 0
        self.best_psnr = 0.0
        self.losses_history = {
            'train': {
                'perceptual': [],
                'adversarial_g': [],
                'adversarial_d': [],
                'total_g': [],
                'total_d': []
            },
            'val': {
                'psnr': [],
                'ssim': []
            }
        }
        
        # W&B setup
        wandb_config = train_config.get('wandb', {})
        self.use_wandb = wandb_config.get('enabled', False) and WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(
                project=wandb_config.get('project', 'super-resolution'),
                name=wandb_config.get('name', 'srgan-training'),
                tags=wandb_config.get('tags', []),
                config=config,
                settings=wandb.Settings(_disable_stats=False)  # Enable detailed stats
            )
            
            # Log model architecture and parameters
            wandb.watch(self.generator, log='all', log_freq=self.log_interval)
            wandb.watch(self.discriminator, log='all', log_freq=self.log_interval)
            
            # Log model parameter counts
            from src.models import count_parameters
            wandb.config.update({
                'model/generator_params': count_parameters(self.generator),
                'model/discriminator_params': count_parameters(self.discriminator),
                'model/total_params': count_parameters(self.generator) + count_parameters(self.discriminator)
            })
            
            # Define custom metrics for better tracking
            wandb.define_metric("train/iter/*", step_metric="global_step")
            wandb.define_metric("epoch/*", step_metric="epoch")
            wandb.define_metric("val/*", step_metric="epoch")
            wandb.define_metric("epoch_summary/*", step_metric="epoch")
        
        self.log_images_interval = wandb_config.get('log_images_interval', 500)
        self.log_images_enabled = wandb_config.get('log_images', True)
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary with average losses for the epoch
        """
        self.generator.train()
        self.discriminator.train()
        
        epoch_losses = {
            'perceptual': 0.0,
            'adversarial_g': 0.0,
            'adversarial_d': 0.0,
            'total_g': 0.0,
            'total_d': 0.0
        }
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs}")
        
        for batch_idx, (lr_images, hr_images) in enumerate(pbar):
            # Move to device
            lr_images = lr_images.to(self.device)
            hr_images = hr_images.to(self.device)
            
            batch_size = lr_images.shape[0]
            
            # ========== Train Generator ==========
            self.optimizer_g.zero_grad()
            
            # Forward pass through generator
            sr_images = self.generator(lr_images)
            
            # Clamp to [0, 1] range
            sr_images = torch.clamp(sr_images, 0, 1)
            
            # Forward pass through discriminator
            fake_output = self.discriminator(sr_images)
            
            # Calculate generator losses
            gen_losses = self.total_loss.forward_generator(
                sr_images, hr_images, fake_output
            )
            
            # Backward pass
            gen_losses['total'].backward()
            
            # Gradient clipping for generator
            train_config = self.config.get('training', {})
            grad_clip_config = train_config.get('gradient_clipping', {})
            if grad_clip_config.get('enabled', False) and grad_clip_config.get('clip_generator', True):
                max_norm = grad_clip_config.get('max_norm', 1.0)
                apply_gradient_clipping(self.generator, max_norm=max_norm)
            
            self.optimizer_g.step()
            
            # ========== Train Discriminator ==========
            self.optimizer_d.zero_grad()
            
            # Forward pass with real images
            real_output = self.discriminator(hr_images)
            
            # Forward pass with fake images (detached to avoid backprop to generator)
            fake_output_detached = self.discriminator(sr_images.detach())
            
            # Calculate discriminator losses
            disc_losses = self.total_loss.forward_discriminator(
                real_output, fake_output_detached
            )
            
            # Backward pass
            disc_losses['total'].backward()
            
            # Gradient clipping for discriminator
            train_config = self.config.get('training', {})
            grad_clip_config = train_config.get('gradient_clipping', {})
            if grad_clip_config.get('enabled', False) and grad_clip_config.get('clip_discriminator', True):
                max_norm = grad_clip_config.get('max_norm', 1.0)
                apply_gradient_clipping(self.discriminator, max_norm=max_norm)
            
            self.optimizer_d.step()
            
            # Accumulate losses
            epoch_losses['perceptual'] += gen_losses['perceptual'].item()
            epoch_losses['adversarial_g'] += gen_losses['adversarial'].item()
            epoch_losses['adversarial_d'] += disc_losses['adversarial'].item()
            epoch_losses['total_g'] += gen_losses['total'].item()
            epoch_losses['total_d'] += disc_losses['total'].item()
            num_batches += 1
            
            # Debug: Check losses for NaN/Inf
            train_config = self.config.get('training', {})
            debug_config = train_config.get('debug', {})
            if debug_config.get('check_losses', True):
                check_losses_for_nan_inf({
                    'generator_total': gen_losses['total'],
                    'generator_perceptual': gen_losses['perceptual'],
                    'generator_adversarial': gen_losses['adversarial'],
                    'discriminator_total': disc_losses['total'],
                    'discriminator_adversarial': disc_losses['adversarial']
                })
            
            # Debug: Check gradient norms (optional, slower)
            if debug_config.get('check_gradients', False):
                if (batch_idx + 1) % debug_config.get('gradient_check_interval', 100) == 0:
                    gen_grad_stats = check_gradient_norms(self.generator, verbose=False)
                    disc_grad_stats = check_gradient_norms(self.discriminator, verbose=False)
                    
                    if self.use_wandb:
                        wandb.log({
                            'debug/generator_grad_norm': gen_grad_stats['total_norm'],
                            'debug/discriminator_grad_norm': disc_grad_stats['total_norm'],
                            'global_step': epoch * len(self.train_loader) + batch_idx
                        })
            
            # Logging
            global_step = epoch * len(self.train_loader) + batch_idx
            
            if (batch_idx + 1) % self.log_interval == 0:
                # Update progress bar
                pbar.set_postfix({
                    'G_Loss': f"{gen_losses['total'].item():.4f}",
                    'D_Loss': f"{disc_losses['total'].item():.4f}",
                    'P_Loss': f"{gen_losses['perceptual'].item():.4f}"
                })
                
                # Log to W&B (iteration-level)
                if self.use_wandb:
                    log_dict = {
                        # Generator losses
                        'train/iter/loss_generator_total': gen_losses['total'].item(),
                        'train/iter/loss_generator_perceptual': gen_losses['perceptual'].item(),
                        'train/iter/loss_generator_adversarial': gen_losses['adversarial'].item(),
                        
                        # Discriminator losses
                        'train/iter/loss_discriminator_total': disc_losses['total'].item(),
                        'train/iter/loss_discriminator_adversarial': disc_losses['adversarial'].item(),
                        
                        # Learning rates
                        'train/iter/lr_generator': get_lr(self.optimizer_g),
                        'train/iter/lr_discriminator': get_lr(self.optimizer_d),
                        
                        # Metadata
                        'epoch': epoch,
                        'global_step': global_step,
                        'batch': batch_idx
                    }
                    
                    # Add pixel loss if available
                    if 'pixel' in gen_losses:
                        log_dict['train/iter/loss_generator_pixel'] = gen_losses['pixel'].item()
                    
                    wandb.log(log_dict)
                
                # Log sample images
                if self.log_images_enabled and global_step % self.log_images_interval == 0:
                    self._log_images(lr_images, sr_images, hr_images, epoch, global_step)
        
        # Calculate averages
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
        
        # Log epoch-level averages to W&B
        if self.use_wandb:
            wandb.log({
                'epoch/train_loss_perceptual': epoch_losses['perceptual'],
                'epoch/train_loss_adversarial_g': epoch_losses['adversarial_g'],
                'epoch/train_loss_adversarial_d': epoch_losses['adversarial_d'],
                'epoch/train_loss_total_g': epoch_losses['total_g'],
                'epoch/train_loss_total_d': epoch_losses['total_d'],
                'epoch/lr_generator': get_lr(self.optimizer_g),
                'epoch/lr_discriminator': get_lr(self.optimizer_d),
                'epoch': epoch
            })
        
        return epoch_losses
    
    def validate(self, epoch: int) -> Dict[str, float]:
        """
        Run validation.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary with validation metrics
        """
        metrics = self.validator.validate(epoch)
        
        # Update best PSNR
        if metrics['psnr'] > self.best_psnr:
            self.best_psnr = metrics['psnr']
            if self.save_best:
                self._save_best_model(epoch, metrics)
        
        # Log to W&B (validation metrics)
        if self.use_wandb:
            wandb.log({
                'val/psnr': metrics['psnr'],
                'val/ssim': metrics['ssim'],
                'val/best_psnr': self.best_psnr,
                'val/num_samples': metrics.get('num_samples', 0),
                'epoch': epoch
            })
        
        return metrics
    
    def train(self, resume_from: Optional[str] = None):
        """
        Main training loop.
        
        Args:
            resume_from: Path to checkpoint to resume from
        """
        # Resume from checkpoint if specified
        if resume_from:
            checkpoint = load_checkpoint(
                resume_from,
                self.generator,
                self.discriminator,
                self.optimizer_g,
                self.optimizer_d,
                self.scheduler_g,
                self.scheduler_d,
                self.device
            )
            self.start_epoch = checkpoint['epoch'] + 1
            self.best_psnr = checkpoint.get('best_psnr', 0.0)
            self.losses_history = checkpoint.get('losses_history', self.losses_history)
            print(f"[INFO] Resuming training from epoch {self.start_epoch}")
        
        print(f"[INFO] Starting training for {self.num_epochs} epochs")
        print(f"[INFO] Training on device: {self.device}")
        print(f"[INFO] Best PSNR: {self.best_psnr:.4f}")
        
        for epoch in range(self.start_epoch, self.num_epochs):
            # Train for one epoch
            train_losses = self.train_epoch(epoch)
            
            # Update learning rate schedulers
            if self.scheduler_g is not None:
                if isinstance(self.scheduler_g, optim.lr_scheduler.ReduceLROnPlateau):
                    # For ReduceLROnPlateau, need validation metric
                    if (epoch + 1) % self.val_interval == 0:
                        val_metrics = self.validate(epoch)
                        self.scheduler_g.step(val_metrics['psnr'])
                        if self.scheduler_d is not None:
                            self.scheduler_d.step(val_metrics['psnr'])
                else:
                    self.scheduler_g.step()
                    if self.scheduler_d is not None:
                        self.scheduler_d.step()
            
            # Validate
            if (epoch + 1) % self.val_interval == 0:
                val_metrics = self.validate(epoch)
                print(f"[INFO] Epoch {epoch+1}: PSNR={val_metrics['psnr']:.4f}, SSIM={val_metrics['ssim']:.4f}")
            
            # Save checkpoint
            if (epoch + 1) % self.save_interval == 0:
                checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch+1:04d}.pth"
                save_checkpoint(
                    str(checkpoint_path),
                    epoch,
                    self.generator,
                    self.discriminator,
                    self.optimizer_g,
                    self.optimizer_d,
                    self.scheduler_g,
                    self.scheduler_d,
                    self.best_psnr,
                    self.losses_history,
                    self.config
                )
            
            # Update history
            for key in train_losses:
                self.losses_history['train'][key].append(train_losses[key])
            
            # Log epoch summary to W&B
            if self.use_wandb:
                # Create summary of epoch
                epoch_summary = {
                    'epoch_summary/train_loss_perceptual': train_losses['perceptual'],
                    'epoch_summary/train_loss_adversarial_g': train_losses['adversarial_g'],
                    'epoch_summary/train_loss_adversarial_d': train_losses['adversarial_d'],
                    'epoch_summary/train_loss_total_g': train_losses['total_g'],
                    'epoch_summary/train_loss_total_d': train_losses['total_d'],
                    'epoch_summary/epoch': epoch
                }
                
                # Add validation metrics if validation was run
                if (epoch + 1) % self.val_interval == 0:
                    val_metrics = self.validator.validate(epoch)
                    epoch_summary.update({
                        'epoch_summary/val_psnr': val_metrics['psnr'],
                        'epoch_summary/val_ssim': val_metrics['ssim'],
                        'epoch_summary/best_psnr': self.best_psnr
                    })
                
                wandb.log(epoch_summary)
        
        print(f"[INFO] Training completed! Best PSNR: {self.best_psnr:.4f}")
        
        # Log training completion to W&B
        if self.use_wandb:
            wandb.log({
                'training/completed': True,
                'training/final_best_psnr': self.best_psnr,
                'training/total_epochs_trained': self.num_epochs
            })
            
            # Create summary of training
            wandb.summary.update({
                'best_psnr': self.best_psnr,
                'final_epoch': self.num_epochs - 1,
                'total_training_steps': (self.num_epochs - self.start_epoch) * len(self.train_loader)
            })
            
            wandb.finish()
    
    def _save_best_model(self, epoch: int, metrics: Dict[str, float]):
        """
        Save best model based on validation PSNR.
        
        Args:
            epoch: Current epoch
            metrics: Validation metrics
        """
        best_model_path = self.checkpoint_dir / "best_model.pth"
        save_checkpoint(
            str(best_model_path),
            epoch,
            self.generator,
            self.discriminator,
            self.optimizer_g,
            self.optimizer_d,
            self.scheduler_g,
            self.scheduler_d,
            self.best_psnr,
            self.losses_history,
            self.config
        )
        print(f"[INFO] Best model saved (PSNR: {self.best_psnr:.4f})")
    
    def _log_images(
        self,
        lr_images: torch.Tensor,
        sr_images: torch.Tensor,
        hr_images: torch.Tensor,
        epoch: int,
        global_step: int
    ):
        """
        Log sample images to W&B.
        
        Args:
            lr_images: Low-resolution images
            sr_images: Super-resolved images
            hr_images: High-resolution target images
            epoch: Current epoch
            global_step: Global step number
        """
        if not self.use_wandb:
            return
        
        # Take first image from batch
        lr_img = tensor_to_image(lr_images[0])
        sr_img = tensor_to_image(sr_images[0])
        hr_img = tensor_to_image(hr_images[0])
        
        # Calculate metrics for logged images
        from src.utils.metrics import calculate_psnr, calculate_ssim
        import torch
        
        # Convert back to tensor for metric calculation
        sr_tensor = torch.from_numpy(sr_img).float() / 255.0
        hr_tensor = torch.from_numpy(hr_img).float() / 255.0
        
        # Permute to (C, H, W) format
        if sr_tensor.ndim == 3:
            sr_tensor = sr_tensor.permute(2, 0, 1)
            hr_tensor = hr_tensor.permute(2, 0, 1)
        
        psnr = calculate_psnr(sr_tensor, hr_tensor, data_range=1.0)
        ssim_val = calculate_ssim(sr_tensor, hr_tensor, data_range=1.0)
        
        # Log images with metrics
        wandb.log({
            'images/lr': wandb.Image(lr_img),
            'images/sr': wandb.Image(sr_img),
            'images/hr': wandb.Image(hr_img),
            'images/sample_psnr': psnr,
            'images/sample_ssim': ssim_val,
            'epoch': epoch,
            'global_step': global_step
        })

