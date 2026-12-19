# training/evaluate.py
"""
Honest evaluation on COCO val2017 person crops.

Accuracy: PCK normalized by torso size (the standard PCK definition, as used on LSP).
  A joint is correct if its pixel error < alpha * torso diameter, where torso
  diameter = distance(left shoulder, right hip) in the original crop's pixels.
  Only people with both of those joints labeled are scored.
  NOTE: the old metric divided by the whole crop size, so PCK@0.5 meant
  "within half the image" - nearly everything passed. Don't use it.

Speed: batch size 1, after warm-up, with torch.cuda.synchronize() so the GPU
  actually finishes before the clock stops.

Not measured: any comparison against a heatmap model (none was trained here).
"""
import json
import os
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from models.pose_model import PoseEstimationModel
from training.dataset import COCOKeypointsDataset
from configs.config import Config

THRESHOLDS = [0.1, 0.2, 0.5]
L_SHOULDER, R_HIP = 5, 12


def torso_pck(pred, target, vis, crop_wh, thresholds):
    """Returns ({alpha: correct}, scored_joints, sum_pixel_error) for one batch."""
    scale = crop_wh[:, None, :]                      # (B,1,2) -> normalized coords to crop pixels
    pred_px, tgt_px = pred * scale, target * scale
    err = torch.norm(pred_px - tgt_px, dim=-1)       # (B,17) pixel error
    torso = torch.norm(tgt_px[:, L_SHOULDER] - tgt_px[:, R_HIP], dim=-1)  # (B,)
    has_torso = (vis[:, L_SHOULDER] > 0) & (vis[:, R_HIP] > 0) & (torso > 1)
    mask = vis * has_torso[:, None].float()
    correct = {a: ((err < a * torso[:, None]).float() * mask).sum().item() for a in thresholds}
    return correct, mask.sum().item(), (err * mask).sum().item()


def measure_latency(model, device, image_size, n_warmup=20, n_runs=200):
    x = torch.randn(1, 3, *image_size, device=device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    with torch.no_grad():
        for _ in range(n_warmup):
            model(x)
        sync()
        start = time.perf_counter()
        for _ in range(n_runs):
            model(x)
        sync()
    return (time.perf_counter() - start) / n_runs * 1000


def evaluate():
    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Using device: {device_name}")

    model = PoseEstimationModel(pretrained=False).to(device)
    ckpt = torch.load(config.WEIGHTS_PATH, map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Loaded best model from epoch {ckpt['epoch'] + 1}")

    dataset = COCOKeypointsDataset(root_dir=config.DATASET_ROOT, split="val2017",
                                   image_size=config.IMAGE_SIZE, return_crop_size=True)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    correct = {a: 0.0 for a in THRESHOLDS}
    scored, err_sum, people = 0.0, 0.0, 0

    print(f"\nEvaluating on {len(dataset)} people...")
    with torch.no_grad():
        for batch_idx, (images, targets, vis, crop_wh) in enumerate(loader):
            preds = model(images.to(device)).float().cpu()
            c, n, e = torso_pck(preds, targets, vis, crop_wh, THRESHOLDS)
            for a in THRESHOLDS:
                correct[a] += c[a]
            scored += n
            err_sum += e
            people += images.size(0)
            if batch_idx % 20 == 0:
                print(f"  Batch {batch_idx}/{len(loader)}")

    latency_ms = measure_latency(model, device, config.IMAGE_SIZE)

    results = {
        "pck_torso": {str(a): round(correct[a] / scored * 100, 1) for a in THRESHOLDS},
        "mean_pixel_error": round(err_sum / scored, 1),
        "people": people,
        "scored_joints": int(scored),
        "latency_ms": round(latency_ms, 2),
        "fps": round(1000 / latency_ms, 1),
        "device": device_name,
        "note": "COCO val2017 person crops (ground-truth boxes). Val set was also used to pick the best epoch.",
    }

    print(f"\n{'='*60}\nEVALUATION RESULTS\n{'='*60}")
    for a in THRESHOLDS:
        print(f"  PCK@{a} (torso):  {results['pck_torso'][str(a)]}%")
    print(f"  Mean error:       {results['mean_pixel_error']} px (in original crop)")
    print(f"  Latency (bs=1):   {results['latency_ms']} ms  ->  {results['fps']} FPS on {device_name}")
    print(f"{'='*60}")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(config.RESULTS_DIR, "evaluation_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(config.RESULTS_DIR, "evaluation_results.txt"), "w") as f:
        for a in THRESHOLDS:
            f.write(f"PCK@{a} (torso-normalized): {results['pck_torso'][str(a)]}%\n")
        f.write(f"Mean pixel error: {results['mean_pixel_error']} px\n")
        f.write(f"Latency (batch 1): {results['latency_ms']} ms\n")
        f.write(f"FPS (batch 1): {results['fps']} on {device_name}\n")
    print("Results saved to results/evaluation_results.json")


def _self_check():
    # Two joints: one exactly right, one off by 30px; torso 100px. PCK@0.2 -> 1/2, PCK@0.5 -> 2/2.
    tgt = torch.zeros(1, 17, 2)
    tgt[0, L_SHOULDER] = torch.tensor([0.0, 0.0])
    tgt[0, R_HIP] = torch.tensor([0.6, 0.8])            # crop 100x100 -> (60,80) -> 100px torso
    pred = tgt.clone()
    pred[0, R_HIP] += torch.tensor([0.3, 0.0])          # 30px off
    vis = torch.zeros(1, 17)
    vis[0, [L_SHOULDER, R_HIP]] = 1
    c, n, e = torso_pck(pred, tgt, vis, torch.tensor([[100.0, 100.0]]), [0.2, 0.5])
    assert (c[0.2], c[0.5], n) == (1, 2, 2) and abs(e - 30) < 1e-4, (c, n, e)


if __name__ == "__main__":
    _self_check()
    evaluate()
