# configs/config.py
"""All hyperparameters in one place."""

class Config:
    # Dataset
    NUM_KEYPOINTS = 17
    IMAGE_SIZE = (256, 192)    # Height x Width
    DATASET_ROOT = "data/raw"
    
    # Model
    BACKBONE = "resnet50"
    PRETRAINED = True           # Use ImageNet weights
    REGRESSION_HIDDEN = 1024    # Hidden layer size
    
    # Training
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    NUM_EPOCHS = 50
    LR_STEP_SIZE = 20
    LR_GAMMA = 0.1
    
    # Inference
    CONFIDENCE_THRESHOLD = 0.5
    
    # Paths
    CHECKPOINT_DIR = "checkpoints"          # full training checkpoints (not in git)
    WEIGHTS_PATH = "weights/pose_model.pth"  # best epoch, float16, in git; used for inference
    LOG_DIR = "logs"
    RESULTS_DIR = "results"