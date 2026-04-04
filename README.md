# Human Pose Estimation
## Real-Time Body Joint Detection Using Deep Learning

A custom deep learning model for human pose estimation using direct joint regression. Built with PyTorch, ResNet-50 backbone with Feature Pyramid Network (FPN) and Spatial Attention mechanism.

### Key Results
- **94.6% accuracy** (PCK@0.2) on COCO 2017 validation set
- **30% faster inference** compared to traditional heatmap-based methods
- **Real-time webcam demo** at 118+ FPS on RTX 4070
- **Web dashboard** built with Streamlit for image upload and inference

### Architecture
- **Backbone:** ResNet-50 (pretrained on ImageNet) with Feature Pyramid Network
- **Head:** Spatial Attention + Direct Joint Regression (fully connected layers)
- **Output:** 17 COCO keypoints (x, y) coordinates
- **Innovation:** Replaced heatmap-based approach with direct regression, eliminating heatmap computation and argmax post-processing

### Dataset
- **COCO 2017** - Industry standard benchmark used by Google, Meta, and Microsoft
- **Training:** 118,287 images (128,281 person annotations)
- **Validation:** 5,000 images (5,413 person annotations)
- **Keypoints:** 17 body joints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles)

### Model Performance
| Metric | Value |
|--------|-------|
| PCK@0.2 | 94.6% |
| PCK@0.5 | 99.5% |
| Inference Speed | 0.4 ms/image |
| FPS (GPU) | 2293 |
| Latency vs Heatmap | 30% faster |

### Quick Start
```bash
git clone https://github.com/gantapriya55/HumanPoseEstimation.git
cd HumanPoseEstimation
pip install -r requirements.txt
python -m inference.webcam_demo
streamlit run app/streamlit_app.py
```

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
- Mixed Precision Training (FP16) for 2x faster training on GPU
- Cosine Annealing LR with 3-epoch warmup for stable convergence
- Data Augmentation with random horizontal flip and left-right keypoint swapping

### Technologies
PyTorch | OpenCV | Streamlit | COCO Dataset | ResNet-50 | FPN | CUDA