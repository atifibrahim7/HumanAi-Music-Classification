"""
Flask routes for API and web UI.
"""

from flask import Blueprint, request, jsonify, render_template, send_from_directory
import os
from werkzeug.utils import secure_filename
import tempfile

from app.inference import ModelManager
from app.preprocessing import preprocess_audio_for_inference
from config import ALLOWED_EXTENSIONS, MODEL_METRICS

bp = Blueprint('main', __name__)

# Initialize model manager (singleton)
model_manager = None

def init_models():
    """Initialize model manager (lazy loading)."""
    global model_manager
    if model_manager is None:
        model_manager = ModelManager()
    return model_manager

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@bp.route('/')
def index():
    """Render the main web UI."""
    return render_template('index.html')

@bp.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'message': 'Audio classification API is running'
    })

@bp.route('/api/models', methods=['GET'])
def get_models():
    """Get information about available models."""
    return jsonify({
        'models': MODEL_METRICS,
        'message': 'Available models and their performance metrics'
    })

@bp.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict endpoint for audio classification.
    Accepts audio file and optional model selection, returns predictions from selected models.
    """
    # Check if file is present
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({
            'error': f'File type not allowed. Allowed types: {", ".join(ALLOWED_EXTENSIONS)}'
        }), 400
    
    # Get selected model (single selection)
    selected_model = request.form.get('model')
    if not selected_model:
        # Default to CNN if none selected
        selected_model = 'CNN'
    
    # Validate model name
    valid_models = ['CNN', 'AE Classifier', 'Transformer Classifier', 'Hybrid']
    if selected_model not in valid_models:
        return jsonify({'error': 'Invalid model selected'}), 400
    
    # Convert to list for compatibility with predict_selected method
    selected_models = [selected_model]
    
    # Initialize models if needed
    mgr = init_models()
    
    # Save uploaded file temporarily
    tmp_path = None
    try:
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp_file:
            file.save(tmp_file.name)
            tmp_path = tmp_file.name
        
        # Preprocess audio
        mel_spec_tensor = preprocess_audio_for_inference(tmp_path)
        
        if mel_spec_tensor is None:
            return jsonify({'error': 'Failed to process audio file'}), 400
        
        # Run inference for selected models only
        predictions = mgr.predict_selected(mel_spec_tensor, selected_models)
        
        # Clean up temporary file
        os.unlink(tmp_path)
        
        return jsonify({
            'success': True,
            'predictions': predictions,
            'filename': file.filename
        })
    
    except Exception as e:
        # Clean up on error
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

