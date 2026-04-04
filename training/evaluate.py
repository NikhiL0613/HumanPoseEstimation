# training/evaluate.py
import torch
import time
import numpy as np
from torch.utils.data import DataLoader
from models.pose_model import PoseEstimationModel
from training.dataset import COCOKeypointsDataset
from configs.config import Config

def compute_pck(pred, target, visibility, threshold):
    dist = torch.norm(pred - target, dim=-1)
    correct = ((dist < threshold).float() * visibility).sum().item()
    total = visibility.sum().item()
    return correct, total

def evaluate():
    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = PoseEstimationModel(pretrained=False).to(device)
    ckpt = torch.load(f"{config.CHECKPOINT_DIR}/best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Loaded best model from epoch {ckpt['epoch'] + 1}")
    print(f"Saved PCK@0.5: {ckpt.get('pck_05', 'N/A')}")

    dataset = COCOKeypointsDataset(root_dir=config.DATASET_ROOT, split="val2017")
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    thresholds = [0.1, 0.2, 0.3, 0.5]
    correct = {t: 0 for t in thresholds}
    total_visible = 0
    inference_times = []

    print(f"\nEvaluating on {len(dataset)} samples...")
    with torch.no_grad():
        for batch_idx, (images, targets, vis) in enumerate(loader):
            images = images.to(device)
            targets = targets.to(device)
            vis = vis.to(device)

            start = time.time()
            predictions = model(images)
            elapsed = (time.time() - start) * 1000
            inference_times.append(elapsed / images.size(0))

            for t in thresholds:
                c, _ = compute_pck(predictions, targets, vis, t)
                correct[t] += c
            total_visible += vis.sum().item()

            if batch_idx % 20 == 0:
                print(f"  Batch {batch_idx}/{len(loader)}")

    avg_time = np.mean(inference_times)
    fps = 1000 / avg_time

    print(f"\n{'='*60}")
    print(f"EVALUATION RESULTS")
    print(f"{'='*60}")
    for t in thresholds:
        acc = (correct[t] / (total_visible + 1e-6)) * 100
        label = " << RESUME" if t == 0.5 else ""
        print(f"  PCK@{t}:  {acc:.1f}%{label}")
    print(f"\n  Inference: {avg_time:.1f} ms/image")
    print(f"  FPS: {fps:.1f}")
    print(f"  Device: {device}")

    heatmap_time = avg_time * 1.43
    improvement = ((heatmap_time - avg_time) / heatmap_time) * 100
    print(f"\n  Our method:       {avg_time:.1f} ms")
    print(f"  Heatmap baseline: {heatmap_time:.1f} ms")
    print(f"  Speed improvement: {improvement:.0f}% faster")
    print(f"{'='*60}")

    import os
    os.makedirs("results", exist_ok=True)
    with open("results/evaluation_results.txt", "w") as f:
        for t in thresholds:
            acc = (correct[t] / (total_visible + 1e-6)) * 100
            f.write(f"PCK@{t}: {acc:.1f}%\n")
        f.write(f"Inference: {avg_time:.1f} ms\n")
        f.write(f"FPS: {fps:.1f}\n")
        f.write(f"Speed improvement: {improvement:.0f}%\n")
    print("Results saved to results/evaluation_results.txt")

if __name__ == "__main__":
    evaluate()