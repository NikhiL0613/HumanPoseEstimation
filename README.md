# Human Pose Estimation
## Real-Time Body Joint Detection Using Deep Learning

A custom deep learning model for human pose estimation using direct joint regression. Built with PyTorch, ResNet-50 backbone with Feature Pyramid Network (FPN) and Spatial Attention mechanism.

### Key Results
- **80.8% PCK@0.2** (torso-normalized) on 5,413 people in COCO 2017 val
- **11.5 px mean joint error** inside the person crop
- **Real-time:** 10–18 ms per image (≈55–100 FPS, batch size 1) on an RTX 4070 Laptop GPU, depending on what else the GPU is doing
- **Web dashboard** built with Streamlit for image upload and inference

### Architecture
- **Backbone:** ResNet-50 (pretrained on ImageNet) with Feature Pyramid Network
- **Head:** Spatial Attention + Direct Joint Regression (fully connected layers)
- **Output:** 17 COCO keypoints (x, y) coordinates
- **Design choice:** Direct regression instead of heatmaps, so there is no heatmap decoding / argmax step (no heatmap baseline was trained, so no speed comparison is claimed)

### Dataset
- **COCO 2017** - Industry standard benchmark used by Google, Meta, and Microsoft
- **Training:** 118,287 images (128,281 person annotations)
- **Validation:** 5,000 images (5,413 person annotations)
- **Keypoints:** 17 body joints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles)

### Model Performance
Measured by `python -m training.evaluate` (results in `results/evaluation_results.json`).

| Metric | Value |
|--------|-------|
| PCK@0.1 (torso) | 53.1% |
| PCK@0.2 (torso) | 80.8% |
| PCK@0.5 (torso) | 96.3% |
| Mean joint error | 11.5 px |
| Latency (batch 1, synchronized) | 10.3 ms (17.6 ms on a busier run) |
| FPS (RTX 4070 Laptop) | 97.5 (56.7 on a busier run) |

**How it's measured:** a joint counts as correct if its error is under α × torso diameter (left shoulder → right hip), in the original crop's pixels. People are cropped from their ground-truth COCO boxes, so this does not include person detection. The val set was also used to pick the best epoch, so treat these as slightly optimistic.

**Limits:** one person per image. The model expects a crop around the person; the app feeds it the whole photo, so it works best when the person fills the frame.

### Quick Start
```bash
git clone https://github.com/NikhiL0613/HumanPoseEstimation.git
cd HumanPoseEstimation
pip install -r requirements.txt
python -m app.server                    # web page: open http://localhost:8600
streamlit run app/streamlit_app.py      # upload a photo (Streamlit version)
python -m inference.webcam_demo         # live webcam (q to quit)
```
The trained weights are included (`weights/pose_model.pth`, best epoch saved in float16, 57 MB), so no training is needed to run the demos. COCO is only needed to train or evaluate.

### Training
```bash
python data/download_data.py
python -m training.train
python -m training.evaluate
```

### Technical Details
- Transfer Learning with ResNet-50 pretrained on ImageNet (1.2M images)
- Feature Pyramid Network for multi-scale feature fusion from layers 2, 3, 4
- Spatial Attention mechanism to focus on joint-relevant regions
- Mixed Precision Training (FP16)
- Cosine Annealing LR with 3-epoch warmup for stable convergence
- Data Augmentation with random horizontal flip and left-right keypoint swapping

### Technologies
PyTorch | OpenCV | Streamlit | COCO Dataset | ResNet-50 | FPN | CUDA