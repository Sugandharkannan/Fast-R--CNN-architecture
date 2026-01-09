import torch
from torch.utils.data import DataLoader
from dataset import VOCDataset
from models.model import get_model
import os
from torchvision.ops import box_iou
import numpy as np
try:
    from torch.amp import autocast, GradScaler
except ImportError:
    # Fallback for older PyTorch versions
    from torch.cuda.amp import autocast, GradScaler
import time

# Optional WandB import (won't fail if not available)
try:
    import wandb
    WANDB_AVAILABLE = True
    # Set WandB API Key (only if wandb is available)
    os.environ['WANDB_API_KEY'] = 'e04caca607af9b7fd9641c9c7ccbc0aa3efd2ebb'
except ImportError:
    WANDB_AVAILABLE = False
    
    print("WandB not available - continuing without logging")

def calculate_mAP(model, val_loader, device, iou_threshold=0.5):
    """Calculate mean Average Precision (mAP) for object detection"""
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for images, targets in val_loader:
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [
                {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v 
                 for k, v in t.items()}
                for t in targets
            ]
            
            # Get predictions
            predictions = model(images)
            
            # Store predictions and targets
            for pred, target in zip(predictions, targets):
                all_predictions.append({
                    'boxes': pred['boxes'].cpu(),
                    'scores': pred['scores'].cpu(),
                    'labels': pred['labels'].cpu()
                })
                all_targets.append({
                    'boxes': target['boxes'].cpu(),
                    'labels': target['labels'].cpu()
                })
    
    # Calculate mAP for each class
    num_classes = 16  # 15 classes + background
    class_aps = []
    
    for class_id in range(1, num_classes):  # Skip background (class 0)
        tp = []
        fp = []
        scores = []
        num_gt = 0
        
        for pred, target in zip(all_predictions, all_targets):
            # Filter predictions for this class
            class_mask = pred['labels'] == class_id
            if class_mask.sum() == 0:
                continue
                
            pred_boxes = pred['boxes'][class_mask]
            pred_scores = pred['scores'][class_mask]
            
            # Filter ground truth for this class
            gt_mask = target['labels'] == class_id
            gt_boxes = target['boxes'][gt_mask] if gt_mask.sum() > 0 else torch.zeros((0, 4))
            
            num_gt += len(gt_boxes)
            
            if len(pred_boxes) == 0:
                continue
            
            # Sort by score
            sorted_indices = torch.argsort(pred_scores, descending=True)
            pred_boxes = pred_boxes[sorted_indices]
            pred_scores = pred_scores[sorted_indices]
            
            # Match predictions to ground truth
            matched = torch.zeros(len(gt_boxes), dtype=torch.bool)
            
            for i, (box, score) in enumerate(zip(pred_boxes, pred_scores)):
                if len(gt_boxes) == 0:
                    fp.append(1)
                    tp.append(0)
                    scores.append(score.item())
                    continue
                
                # Calculate IoU
                ious = box_iou(box.unsqueeze(0), gt_boxes).squeeze(0)
                max_iou, max_idx = ious.max(0)
                
                if max_iou >= iou_threshold and not matched[max_idx]:
                    tp.append(1)
                    fp.append(0)
                    matched[max_idx] = True
                else:
                    tp.append(0)
                    fp.append(1)
                
                scores.append(score.item())
        
        if num_gt == 0 or len(tp) == 0:
            continue
        
        # Calculate AP
        tp = np.array(tp)
        fp = np.array(fp)
        scores = np.array(scores)
        
        # Sort by score
        sorted_indices = np.argsort(-scores)
        tp = tp[sorted_indices]
        fp = fp[sorted_indices]
        
        # Calculate cumulative TP and FP
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        # Calculate precision and recall
        recalls = tp_cumsum / num_gt if num_gt > 0 else np.zeros_like(tp_cumsum)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-8)
        
        # Calculate AP using 11-point interpolation
        ap = 0.0
        for t in np.arange(0, 1.1, 0.1):
            if np.sum(recalls >= t) == 0:
                p = 0
            else:
                p = np.max(precisions[recalls >= t])
            ap += p / 11.0
        
        class_aps.append(ap)
    
    mAP = np.mean(class_aps) if len(class_aps) > 0 else 0.0
    return mAP, class_aps


def main():
    # ---------------------------
    # Device and Training Settings
    # ---------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()
    
    print("Using device:", device)
    
    # ---------------------------
    # Initialize WandB (Optional - disabled by default to avoid complications)
    # ---------------------------
    use_wandb = False  # Set to True if you want WandB logging
    if use_wandb and WANDB_AVAILABLE:
        try:
            wandb.init(
                project="faster-rcnn-human-animal",
                config={
                    "learning_rate": 0.005,
                    "momentum": 0.9,
                    "weight_decay": 0.0005,
                    "batch_size": 4 if torch.cuda.is_available() else 2,
                    "num_epochs": 6,
                    "num_classes": 16,
                    "device": str(device),
                    "mixed_precision": use_amp
                },
                resume="allow"
            )
            print("WandB initialized successfully")
        except Exception as e:
            print(f"Warning: WandB initialization failed: {e}")
            print("Continuing without WandB logging...")
            use_wandb = False
    else:
        if not WANDB_AVAILABLE:
            print("WandB not available - training without logging")
        else:
            print("WandB logging disabled (set use_wandb=True to enable)")

    # ---------------------------
    # Paths
    # ---------------------------
    TRAIN_IMG_DIR = "dataset/train/images"
    TRAIN_ANN_DIR = "dataset/train/annotations"

    VAL_IMG_DIR = "dataset/val/images"
    VAL_ANN_DIR = "dataset/val/annotations"

    # ---------------------------
    # Dataset
    # ---------------------------
    train_dataset = VOCDataset(
        image_dir=TRAIN_IMG_DIR,
        annotation_dir=TRAIN_ANN_DIR
    )

    val_dataset = VOCDataset(
        image_dir=VAL_IMG_DIR,
        annotation_dir=VAL_ANN_DIR
    )

    def collate_fn(batch):
        return tuple(zip(*batch))

    # Optimize batch size based on GPU memory
    batch_size = 4 if torch.cuda.is_available() else 2
    val_batch_size = 2 if torch.cuda.is_available() else 1
    
    # Try to use multiple workers if not on Windows (can be overridden)
    num_workers = 4 if torch.cuda.is_available() and os.name != 'nt' else 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None,
        drop_last=True  # Avoid variable batch sizes
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None
    )
    
    print(f"Batch size: {batch_size} (train), {val_batch_size} (val)")
    print(f"DataLoader workers: {num_workers}")

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Train loader batches: {len(train_loader)}")  # debug

    # ---------------------------
    # Model
    # ---------------------------
    NUM_CLASSES = 16  # 15 classes + background

    model = get_model(NUM_CLASSES)
    model.to(device)
    
    # Note: torch.compile disabled - requires Triton which may not be available
    # Uncomment below if you have Triton installed and want to use it
    # if hasattr(torch, 'compile') and torch.cuda.is_available():
    #     try:
    #         model = torch.compile(model, mode='reduce-overhead')
    #         print("Using torch.compile for faster training...")
    #     except Exception as e:
    #         print(f"torch.compile failed: {e}. Continuing without it...")
    
    # Mixed precision training scaler
    if use_amp:
        try:
            scaler = GradScaler('cuda')  # New API
        except (TypeError, ValueError):
            scaler = GradScaler()  # Fallback for older versions
    else:
        scaler = None
    
    if use_amp:
        print("Using Mixed Precision Training (AMP) for 2x speedup")

    # ---------------------------
    # Optimizer
    # ---------------------------
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0005
    )

    # ---------------------------
    # Training Loop Configuration
    # ---------------------------
    num_epochs = 10  # Total number of epochs
    validate_every_n_epochs = 3  # Only validate every 3 epochs to save time (increased from 2)
    calculate_map_every_n_epochs = 5  # Only calculate mAP every 5 epochs (it's slow, increased from 3)
    save_checkpoint_every = 1  # Save checkpoint after every epoch
    
    # Resume training from checkpoint if available
    start_epoch = 0
    resume_from_checkpoint = True  # Set to False to start fresh
    checkpoint_path = os.path.join("checkpoints", "latest_checkpoint.pth")
    
    if resume_from_checkpoint and os.path.exists(checkpoint_path):
        print(f"📂 Found checkpoint: {checkpoint_path}")
        print("Loading checkpoint to resume training...")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            
            # Validate checkpoint structure
            required_keys = ['epoch', 'model_state_dict', 'optimizer_state_dict']
            if not all(key in checkpoint for key in required_keys):
                raise ValueError("Checkpoint missing required keys")
            
            # Try to load model state
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            
            training_metrics = checkpoint.get('training_metrics', {
                'train_losses': [],
                'val_losses': [],
                'map_scores': [],
                'epoch_times': []
            })
            
            print(f"✅ Resumed from epoch {start_epoch}/{num_epochs}")
            if training_metrics['train_losses']:
                print(f"   Previous training loss: {training_metrics['train_losses'][-1]:.6f}")
            else:
                print("   No previous metrics")
                
        except (RuntimeError, ValueError, KeyError, EOFError) as e:
            print(f"⚠️  Error loading checkpoint: {e}")
            print("   Checkpoint file appears to be corrupted or incomplete.")
            print("   Starting fresh training instead...")
            
            # Try to backup corrupted checkpoint
            try:
                corrupted_backup = checkpoint_path.replace('.pth', '_corrupted_backup.pth')
                import shutil
                shutil.move(checkpoint_path, corrupted_backup)
                print(f"   Moved corrupted checkpoint to: {corrupted_backup}")
            except:
                pass
            
            start_epoch = 0
            training_metrics = {
                'train_losses': [],
                'val_losses': [],
                'map_scores': [],
                'epoch_times': []
            }
    else:
        if resume_from_checkpoint:
            print("ℹ️  No checkpoint found, starting fresh training")
        training_metrics = {
            'train_losses': [],
            'val_losses': [],
            'map_scores': [],
            'epoch_times': []
        }
    
    # Track metrics for final summary
    training_metrics = {
        'train_losses': [],
        'val_losses': [],
        'map_scores': [],
        'epoch_times': []
    }
    
    # Checkpoint directory
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Function to save checkpoint
    def save_checkpoint(epoch, model, optimizer, metrics, is_best=False):
        try:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'training_metrics': metrics,
                'num_epochs': num_epochs
            }
            
            # Save latest checkpoint (atomic write - save to temp first, then rename)
            latest_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
            temp_path = os.path.join(checkpoint_dir, 'latest_checkpoint_temp.pth')
            torch.save(checkpoint, temp_path)
            
            # Atomic rename (Windows compatible)
            if os.path.exists(latest_path):
                try:
                    os.remove(latest_path)
                except:
                    pass
            try:
                os.rename(temp_path, latest_path)
            except:
                # Fallback: copy if rename fails
                import shutil
                shutil.copy2(temp_path, latest_path)
                os.remove(temp_path)
            
            # Save epoch-specific checkpoint
            epoch_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth')
            torch.save(checkpoint, epoch_path)
            
            # Save best model if applicable
            if is_best:
                best_path = os.path.join(checkpoint_dir, 'best_model.pth')
                torch.save(checkpoint, best_path)
                print(f"  💾 Best model saved to {best_path}")
            
            return latest_path, epoch_path
        except Exception as e:
            print(f"  ⚠️  Error saving checkpoint: {e}")
            return None, None

    for epoch in range(start_epoch, num_epochs):
        epoch_start_time = time.time()
        print(f"\nEpoch {epoch+1}/{num_epochs} started")
        model.train()
        epoch_loss = 0.0
        epoch_loss_dict = {}
        batch_count = 0

        try:
            for batch_idx, (images, targets) in enumerate(train_loader):
                # Progress indicator every 200 batches (less frequent to reduce overhead)
                if batch_idx % 200 == 0:
                    print(f"  Processing batch {batch_idx+1}/{len(train_loader)}...")
                
                # Move data to device (non-blocking for faster transfer)
                images = [img.to(device, non_blocking=True) for img in images]
                targets = [
                    {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                     for k, v in t.items()}
                    for t in targets
                ]

                # Forward pass with mixed precision
                optimizer.zero_grad()
                
                if use_amp:
                    try:
                        with autocast('cuda'):  # New API
                            loss_dict = model(images, targets)
                            losses = sum(loss for loss in loss_dict.values())
                    except (TypeError, ValueError):
                        with autocast():  # Fallback for older versions
                            loss_dict = model(images, targets)
                            losses = sum(loss for loss in loss_dict.values())
                    
                    # Backward pass with gradient scaling
                    scaler.scale(losses).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss_dict = model(images, targets)
                    losses = sum(loss for loss in loss_dict.values())
                    losses.backward()
                    optimizer.step()

                # Accumulate losses
                epoch_loss += losses.item()
                for key, value in loss_dict.items():
                    if key not in epoch_loss_dict:
                        epoch_loss_dict[key] = 0.0
                    epoch_loss_dict[key] += value.item()
                
                batch_count += 1
                
                # Log batch metrics to wandb every 200 batches (less frequent)
                if use_wandb and batch_idx % 200 == 0 and batch_idx > 0:
                    wandb.log({
                        "batch_loss": losses.item(),
                        "batch": batch_idx,
                        "epoch": epoch + 1
                    })

            # Calculate average losses
            avg_loss = epoch_loss / batch_count if batch_count > 0 else 0.0
            avg_loss_dict = {k: v / batch_count for k, v in epoch_loss_dict.items()}
            
            epoch_time = time.time() - epoch_start_time
            training_metrics['train_losses'].append(avg_loss)
            training_metrics['epoch_times'].append(epoch_time)
            
            print(f"Epoch [{epoch+1}/{num_epochs}] | Training Loss: {avg_loss:.4f} | Time: {epoch_time:.2f}s")
            print(f"  Loss components: {', '.join([f'{k}: {v:.4f}' for k, v in avg_loss_dict.items()])}")
            
            # Validation (only every N epochs to save time)
            # Skip validation on first epoch to speed up initial training
            should_validate = ((epoch + 1) % validate_every_n_epochs == 0 or epoch == num_epochs - 1) and epoch > 0
            should_calculate_map = ((epoch + 1) % calculate_map_every_n_epochs == 0 or epoch == num_epochs - 1) and epoch > 0
            
            avg_val_loss = 0.0
            mAP = 0.0
            
            if should_validate:
                val_start_time = time.time()
                print("  Running validation...")
                val_loss = 0.0
                val_batch_count = 0
                
                # Temporarily set to train mode to get loss
                model.train()
                with torch.no_grad():
                    for images, targets in val_loader:
                        images = [img.to(device, non_blocking=True) for img in images]
                        targets = [
                            {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                             for k, v in t.items()}
                            for t in targets
                        ]
                        
                        # Get validation loss (faster with mixed precision)
                        # Note: Need train mode to get loss_dict, eval mode returns predictions
                        if use_amp:
                            try:
                                with autocast('cuda'):  # New API
                                    loss_dict = model(images, targets)
                            except (TypeError, ValueError):
                                with autocast():  # Fallback
                                    loss_dict = model(images, targets)
                        else:
                            loss_dict = model(images, targets)
                        
                        # Handle both dict and list returns
                        if isinstance(loss_dict, dict):
                            val_loss += sum(loss for loss in loss_dict.values()).item()
                        elif isinstance(loss_dict, list):
                            # If it's a list, it's predictions - skip loss calculation
                            continue
                        else:
                            val_loss += loss_dict.item() if hasattr(loss_dict, 'item') else float(loss_dict)
                        val_batch_count += 1
                
                if val_batch_count > 0:
                    avg_val_loss = val_loss / val_batch_count
                    training_metrics['val_losses'].append(avg_val_loss)
                    val_time = time.time() - val_start_time
                    print(f"  Validation Loss: {avg_val_loss:.4f} | Time: {val_time:.2f}s")
                else:
                    avg_val_loss = 0.0
                    print("  Warning: Could not calculate validation loss (model returned predictions instead)")
                
                # Set back to eval mode for mAP calculation
                model.eval()
                
                # Calculate mAP (only every N epochs as it's slow)
                if should_calculate_map:
                    map_start_time = time.time()
                    print("  Calculating mAP...")
                    mAP, class_aps = calculate_mAP(model, val_loader, device)
                    training_metrics['map_scores'].append(mAP)
                    map_time = time.time() - map_start_time
                    print(f"  mAP: {mAP:.4f} | Time: {map_time:.2f}s")
                
                # Set back to train mode for next epoch
                model.train()
            else:
                print(f"  Skipping validation (validate every {validate_every_n_epochs} epochs)")
            
            # Log metrics to wandb
            log_dict = {
                "epoch": epoch + 1,
                "train_loss": avg_loss,
                "epoch_time": epoch_time,
                "learning_rate": optimizer.param_groups[0]['lr']
            }
            
            if should_validate:
                log_dict["val_loss"] = avg_val_loss
            if should_calculate_map:
                log_dict["mAP"] = mAP
            
            # Add individual loss components
            for key, value in avg_loss_dict.items():
                log_dict[f"train_{key}"] = value
            
            if use_wandb:
                wandb.log(log_dict)
            
            # Save checkpoint after each epoch
            if (epoch + 1) % save_checkpoint_every == 0:
                is_best = False
                if training_metrics['val_losses']:
                    is_best = avg_val_loss == min(training_metrics['val_losses'])
                elif training_metrics['train_losses']:
                    is_best = avg_loss == min(training_metrics['train_losses'])
                
                latest_path, epoch_path = save_checkpoint(
                    epoch, model, optimizer, training_metrics, is_best
                )
                if (epoch + 1) % 2 == 0:  # Print every 2 epochs to reduce spam
                    print(f"  💾 Checkpoint saved: {os.path.basename(epoch_path)}")
        
        except KeyboardInterrupt:
            print(f"\n⚠️  Training interrupted at epoch {epoch+1}")
            print("Saving checkpoint before exit...")
            save_checkpoint(epoch, model, optimizer, training_metrics, is_best=False)
            print(f"✅ Checkpoint saved. You can resume training from epoch {epoch+1}")
            raise
        except Exception as e:
            batch_info = f"batch {batch_idx+1}" if 'batch_idx' in locals() else "unknown batch"
            print(f"\n❌ Error during training at epoch {epoch+1}, {batch_info}:")
            print(f"Error type: {type(e).__name__}")
            print(f"Error message: {str(e)}")
            print("Saving checkpoint before exit...")
            try:
                save_checkpoint(epoch, model, optimizer, training_metrics, is_best=False)
                print("✅ Checkpoint saved despite error")
            except:
                pass
            import traceback
            traceback.print_exc()
            raise

    # ---------------------------
    # Save Final Model and Log Metrics
    # ---------------------------
    os.makedirs("weights", exist_ok=True)
    model_path = "weights/faster_rcnn_human_animal.pth"
    
    # Save final model state dict
    torch.save(model.state_dict(), model_path)
    
    # Also save complete checkpoint
    final_checkpoint = {
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'training_metrics': training_metrics,
        'num_epochs': num_epochs
    }
    final_checkpoint_path = os.path.join(checkpoint_dir, 'final_checkpoint.pth')
    torch.save(final_checkpoint, final_checkpoint_path)
    
    print(f"\n{'='*60}")
    print(f"✅ Final model saved to: {os.path.abspath(model_path)}")
    print(f"✅ Final checkpoint saved to: {os.path.abspath(final_checkpoint_path)}")
    print(f"{'='*60}")
    
    # Save training metrics to file
    metrics_file = "training_metrics.txt"
    with open(metrics_file, 'w') as f:
        f.write("="*60 + "\n")
        f.write("Training Metrics Summary\n")
        f.write("="*60 + "\n\n")
        f.write(f"Model saved to: {os.path.abspath(model_path)}\n")
        f.write(f"Training samples: {len(train_dataset)}\n")
        f.write(f"Validation samples: {len(val_dataset)}\n")
        f.write(f"Total epochs: {num_epochs}\n")
        f.write(f"Batch size: {batch_size}\n")
        f.write(f"Mixed Precision (AMP): {use_amp}\n\n")
        f.write("="*60 + "\n")
        f.write("Training Loss History\n")
        f.write("="*60 + "\n")
        for i, loss in enumerate(training_metrics['train_losses'], 1):
            f.write(f"Epoch {i}: {loss:.6f}\n")
        
        if training_metrics['val_losses']:
            f.write("\n" + "="*60 + "\n")
            f.write("Validation Loss History\n")
            f.write("="*60 + "\n")
            val_epochs = [i*validate_every_n_epochs for i in range(1, len(training_metrics['val_losses'])+1)]
            val_epochs[-1] = num_epochs  # Last epoch always validated
            for epoch, loss in zip(val_epochs, training_metrics['val_losses']):
                f.write(f"Epoch {epoch}: {loss:.6f}\n")
        
        if training_metrics['map_scores']:
            f.write("\n" + "="*60 + "\n")
            f.write("mAP Scores History\n")
            f.write("="*60 + "\n")
            map_epochs = [i*calculate_map_every_n_epochs for i in range(1, len(training_metrics['map_scores'])+1)]
            map_epochs[-1] = num_epochs  # Last epoch always calculated
            for epoch, map_score in zip(map_epochs, training_metrics['map_scores']):
                f.write(f"Epoch {epoch}: {map_score:.6f}\n")
        
        f.write("\n" + "="*60 + "\n")
        f.write("Summary Statistics\n")
        f.write("="*60 + "\n")
        if training_metrics['train_losses']:
            f.write(f"Best Training Loss: {min(training_metrics['train_losses']):.6f} (Epoch {training_metrics['train_losses'].index(min(training_metrics['train_losses']))+1})\n")
            f.write(f"Final Training Loss: {training_metrics['train_losses'][-1]:.6f}\n")
        if training_metrics['val_losses']:
            f.write(f"Best Validation Loss: {min(training_metrics['val_losses']):.6f}\n")
            f.write(f"Final Validation Loss: {training_metrics['val_losses'][-1]:.6f}\n")
        if training_metrics['map_scores']:
            f.write(f"Best mAP: {max(training_metrics['map_scores']):.6f}\n")
            f.write(f"Final mAP: {training_metrics['map_scores'][-1]:.6f}\n")
        if training_metrics['epoch_times']:
            avg_time = sum(training_metrics['epoch_times']) / len(training_metrics['epoch_times'])
            total_time = sum(training_metrics['epoch_times'])
            f.write(f"Average Epoch Time: {avg_time:.2f}s\n")
            f.write(f"Total Training Time: {total_time:.2f}s ({total_time/60:.2f} minutes)\n")
    
    print(f"📊 Metrics saved to: {os.path.abspath(metrics_file)}")
    
    # Log model artifact to wandb
    if use_wandb:
        wandb.save(model_path)
        wandb.finish()
        print("Training completed and logged to wandb!")
    else:
        print("Training completed!")
    
    # Print summary to console
    print(f"\n{'='*60}")
    print("📊 Training Summary")
    print(f"{'='*60}")
    if training_metrics['train_losses']:
        print(f"✅ Best Training Loss: {min(training_metrics['train_losses']):.6f}")
        print(f"✅ Final Training Loss: {training_metrics['train_losses'][-1]:.6f}")
    if training_metrics['val_losses']:
        print(f"✅ Best Validation Loss: {min(training_metrics['val_losses']):.6f}")
        print(f"✅ Final Validation Loss: {training_metrics['val_losses'][-1]:.6f}")
    if training_metrics['map_scores']:
        print(f"✅ Best mAP: {max(training_metrics['map_scores']):.6f}")
        print(f"✅ Final mAP: {training_metrics['map_scores'][-1]:.6f}")
    if training_metrics['epoch_times']:
        total_time = sum(training_metrics['epoch_times'])
        print(f"⏱️  Total Training Time: {total_time/60:.2f} minutes ({total_time:.2f}s)")
    
    print(f"\n{'='*60}")
    print("📁 Files created:")
    print(f"  - Model weights: {os.path.abspath(model_path)}")
    print(f"  - Training metrics: {os.path.abspath(metrics_file)}")
    print(f"  - Checkpoints directory: {os.path.abspath(checkpoint_dir)}")
    print(f"    • Latest: {os.path.join(checkpoint_dir, 'latest_checkpoint.pth')}")
    print(f"    • Final: {os.path.join(checkpoint_dir, 'final_checkpoint.pth')}")
    if os.path.exists(os.path.join(checkpoint_dir, 'best_model.pth')):
        print(f"    • Best: {os.path.join(checkpoint_dir, 'best_model.pth')}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
