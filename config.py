"""
Configuration file for the Flask application.
"""

import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).parent

# Model configuration (matching training notebook)
SAMPLE_RATE = 16000
DURATION = 5.0
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
AE_LATENT_DIM = 256
TRANSFORMER_DIM = 512
HYBRID_DIM = 768

# Model paths
WORKING_DIR = BASE_DIR / "working_dir"
CHECKPOINTS_DIR = WORKING_DIR / "checkpoints"
EMBEDDINGS_DIR = WORKING_DIR / "embeddings"
RESULTS_DIR = WORKING_DIR / "results"

# Model checkpoint paths
MODEL_PATHS = {
    "cnn": CHECKPOINTS_DIR / "cnn_best.pth",
    "ae_classifier": CHECKPOINTS_DIR / "ae_classifier_best.pth",
    "transformer_classifier": CHECKPOINTS_DIR / "transformer_classifier_best.pth",
    "hybrid": CHECKPOINTS_DIR / "hybrid_best.pth",
    "ae": CHECKPOINTS_DIR / "ae_best.pth",  # For AE encoder
}

# Embedding paths (for models that need pre-extracted embeddings)
EMBEDDING_PATHS = {
    "transformer": EMBEDDINGS_DIR / "transformer_embeddings.npz",
    "ae_latents": EMBEDDINGS_DIR / "ae_latents.npz",
}

# Flask configuration
FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.getenv("FLASK_PORT", 5002))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "False").lower() == "true"

# File upload configuration
MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 50 MB
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'ogg', 'm4a', 'aac'}

# Model evaluation metrics (from evaluation_metrics.json)
MODEL_METRICS = {
    "CNN": {
        "accuracy": 0.8550440744368266,
        "precision": 0.873972602739726,
        "recall": 0.7577197149643705,
        "f1_score": 0.811704834605598,
        "roc_auc": 0.9297070467141726,
    },
    "AE Classifier": {
        "accuracy": 0.7482859941234085,
        "precision": 0.7081218274111675,
        "recall": 0.66270783847981,
        "f1_score": 0.6846625766871165,
        "roc_auc": 0.8391963578780681,
    },
    "Transformer Classifier": {
        "accuracy": 0.7737512242899118,
        "precision": 0.693089430894309,
        "recall": 0.8099762470308789,
        "f1_score": 0.7469879518072289,
        "roc_auc": 0.856076801266825,
    },
    "Hybrid": {
        "accuracy": 0.7668952007835456,
        "precision": 0.7215496368038741,
        "recall": 0.7078384798099763,
        "f1_score": 0.7146282973621103,
        "roc_auc": 0.8451702296120349,
    },
}

