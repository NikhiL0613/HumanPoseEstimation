# training/train.py
import os
import time
import math
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from training.dataset import COCOKeypointsDataset
from training.losses import KeypointLoss
from models.pose_model import PoseEstimationModel
from configs.config import Config

def train():
    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Datasets
    print("Loading datasets...")
    train_dataset = COCOKeypointsDataset(root_dir=config.DATASET_ROOT, split="train2017", image_size=config.IMAGE_SIZE, augment=True)
    val_dataset = COCOKeypointsDataset(root_dir=config.DATASET_ROOT, split="val2017", image_size=config.IMAGE_SIZE, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    print(f"Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"Val:   {len(val_dataset)} samples, {len(val_loader)} batches")

    # Model
    model = PoseEstimationModel(pretrained=config.PRETRAINED).to(device)
    criterion = KeypointLoss()
    
    # Optimizer with different LR for backbone vs head
    backbone_params = list(model.backbone.parameters())
    head_params = list(model.head.parameters())
    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': config.LEARNING_RATE * 0.1},
        {'params': head_params, 'lr': config.LEARNING_RATE},
    ], weight_decay=config.WEIGHT_DECAY)
    
    # Cosine annealing with warmup
    warmup_epochs = 3
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / (config.NUM_EPOCHS - warmup_epochs)
            return 0.5 * (1 + math.cos(math.pi * progress))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Mixed precision for faster training
    scaler = GradScaler()

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    best_val_loss = float('inf')
    best_accuracy = 0

    print(f"\n{'='*60}")
    print(f"ENHANCED TRAINING - {config.NUM_EPOCHS} EPOCHS")
    print(f"Features: FPN + Spatial Attention + Mixed Precision")
    print(f"{'='*60}\n")

    for epoch in range(config.NUM_EPOCHS):
        model.train()
        train_loss = 0
        start_time = time.time()

        for batch_idx, (images, targets, vis) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            vis = vis.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            
            with autocast():
                predictions = model(images)
                loss = criterion(predictions, targets, vis)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

            if batch_idx % 100 == 0:
                print(f"  Epoch {epoch+1}/{config.NUM_EPOCHS} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")

        # Validation
        model.eval()
        val_loss = 0
        correct_02 = 0
        correct_05 = 0
        total_kps = 0

        with torch.no_grad():
            for images, targets, vis in val_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                vis = vis.to(device, non_blocking=True)

                with autocast():
                    predictions = model(images)
                    loss = criterion(predictions, targets, vis)
                val_loss += loss.item()

                dist = torch.norm(predictions.float() - targets.float(), dim=-1)
                correct_02 += ((dist < 0.2).float() * vis).sum().item()
                correct_05 += ((dist < 0.5).float() * vis).sum().item()
                total_kps += vis.sum().item()

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        pck_02 = (correct_02 / (total_kps + 1e-6)) * 100
        pck_05 = (correct_05 / (total_kps + 1e-6)) * 100
        elapsed = time.time() - start_time

        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{config.NUM_EPOCHS} COMPLETE ({elapsed:.0f}s)")
        print(f"  Train Loss:    {avg_train:.4f}")
        print(f"  Val Loss:      {avg_val:.4f}")
        print(f"  PCK@0.2:       {pck_02:.1f}%")
        print(f"  PCK@0.5:       {pck_05:.1f}%  ← RESUME METRIC")
        print(f"  LR backbone:   {optimizer.param_groups[0]['lr']:.6f}")
        print(f"  LR head:       {optimizer.param_groups[1]['lr']:.6f}")
        print(f"{'='*60}\n")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_accuracy = pck_05
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'pck_02': pck_02,
                'pck_05': pck_05,
            }, os.path.join(config.CHECKPOINT_DIR, "best_model.pth"))
            print(f"  >>> BEST MODEL SAVED! PCK@0.5: {pck_05:.1f}% <<<\n")

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'val_loss': avg_val,
            'pck_05': pck_05,
        }, os.path.join(config.CHECKPOINT_DIR, "latest_model.pth"))

        scheduler.step()

    print(f"\nTRAINING COMPLETE! Best PCK@0.5: {best_accuracy:.1f}%")

if __name__ == "__main__":
    train()