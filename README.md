# Audio Classification Flask App

A Dockerized Flask application for classifying audio files as AI-generated or human-composed music using multiple deep learning models.

## Features

- **4 Classification Models:**
  - CNN Classifier (85.5% accuracy)
  - AE Classifier (74.8% accuracy)
  - Transformer Classifier (77.4% accuracy)
  - Hybrid Classifier (76.7% accuracy)

- **REST API** for programmatic access
- **Web UI** for easy file uploads and visualization
- **ARM64 Support** - Works on Mac M4 and other ARM-based systems
- **Dockerized** for easy deployment

## Prerequisites

- Docker Desktop (for Mac M4, ensure you have Docker Desktop installed)
- OR Python 3.10+ with pip (for local development)

## Quick Start

### Using Docker (Recommended)

1. **Build the Docker image:**
   ```bash
   docker build -t audio-classifier .
   ```

   For Mac M4 (ARM64), Docker will automatically build for the correct architecture.

2. **Run the container:**
   ```bash
   docker run -p 5002:5002 audio-classifier
   ```

   Or using docker-compose:
   ```bash
   docker-compose up
   ```

3. **Access the application:**
   - Web UI: http://localhost:5002
   - API Health: http://localhost:5002/api/health

### Local Development (Without Docker)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   For Mac M4, PyTorch will automatically install the ARM64 version.

2. **Run the Flask app:**
   ```bash
   export FLASK_APP=app
   export FLASK_ENV=development
   flask run
   ```

   Or using Python directly:
   ```bash
   python -m flask run
   ```

## API Endpoints

### Health Check
```bash
GET /api/health
```

### Get Model Information
```bash
GET /api/models
```

### Predict (Audio Classification)
```bash
POST http://localhost:5002/api/predict
Content-Type: multipart/form-data

file: <audio_file>
```

**Response:**
```json
{
  "success": true,
  "filename": "example.wav",
  "predictions": {
    "CNN": {
      "prediction": "AI",
      "confidence": 0.92,
      "probabilities": {
        "Human": 0.08,
        "AI": 0.92
      }
    },
    "AE Classifier": { ... },
    "Transformer Classifier": { ... },
    "Hybrid": { ... }
  }
}
```

## Supported Audio Formats

- WAV
- MP3
- FLAC
- OGG
- M4A
- AAC

Maximum file size: 50 MB

## Project Structure

```
minahil/
├── app/
│   ├── __init__.py          # Flask app initialization
│   ├── models.py            # Model architecture definitions
│   ├── preprocessing.py     # Audio preprocessing
│   ├── inference.py         # Model loading and inference
│   ├── routes.py            # Flask routes
│   ├── templates/
│   │   └── index.html       # Web UI
│   └── static/
│       ├── css/
│       │   └── style.css
│       └── js/
│           └── main.js
├── working_dir/             # Model checkpoints and data
│   ├── checkpoints/         # Trained model weights
│   └── embeddings/         # Pre-extracted embeddings
├── config.py                # Configuration
├── requirements.txt         # Python dependencies
├── Dockerfile              # Docker image definition
├── docker-compose.yml      # Docker Compose configuration
└── README.md               # This file
```

## Model Details

All models were trained on the MusicEval dataset with the following configuration:
- Sample Rate: 16 kHz
- Duration: 5 seconds
- Mel-spectrogram: 128 bands
- Input Shape: (1, 128, 157)

### Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| CNN | 85.5% | 87.4% | 75.8% | 81.2% | 93.0% |
| AE Classifier | 74.8% | 70.8% | 66.3% | 68.5% | 83.9% |
| Transformer Classifier | 77.4% | 69.3% | 81.0% | 74.7% | 85.6% |
| Hybrid | 76.7% | 72.2% | 70.8% | 71.5% | 84.5% |

## Troubleshooting

### Mac M4 Issues

1. **PyTorch not installing correctly:**
   - Ensure you're using Python 3.10+
   - PyTorch 2.0+ has native ARM64 support
   - Try: `pip install torch torchvision torchaudio`

2. **Docker build fails:**
   - Ensure Docker Desktop is running
   - Check Docker Desktop settings for platform emulation

3. **Model loading errors:**
   - Verify all checkpoint files exist in `working_dir/checkpoints/`
   - Check file permissions

### General Issues

1. **Audio processing fails:**
   - Ensure audio file is valid and not corrupted
   - Check file format is supported
   - Verify file size is under 50 MB

2. **Port already in use:**
   - Default port is 5002 (changed from 5000 to avoid Mac conflicts)
   - Change port in `docker-compose.yml` or use `-p` flag with docker run

## Development

To modify the application:

1. Make changes to the code
2. Rebuild Docker image: `docker build -t audio-classifier .`
3. Restart container: `docker-compose restart`

For local development without Docker, use Flask's auto-reload:
```bash
export FLASK_ENV=development
flask run
```

## License

This project is for educational/research purposes.

## Acknowledgments

- Models trained on the MusicEval dataset
- PyTorch for deep learning framework
- Flask for web framework

