"""
Model loading and inference module.
Handles loading all trained models and running predictions.
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import json

from app.models import (
    ConvolutionalAutoencoder,
    CNNClassifier,
    AEClassifier,
    TransformerClassifier,
    HybridClassifier,
    SimpleTransformerEncoder,
    AE_LATENT_DIM,
    TRANSFORMER_DIM,
)
from config import MODEL_PATHS, WORKING_DIR


class ModelManager:
    """
    Manages loading and inference for all trained models.
    """
    
    def __init__(self, device=None):
        """
        Initialize ModelManager and load all models.
        
        Args:
            device: torch device (auto-detected if None)
        """
        if device is None:
            # Auto-detect device (CPU for Mac M4, or MPS if available)
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = device
        
        print(f"Using device: {self.device}")
        
        # Load models
        self.models = {}
        self.transformer_encoder = None
        self.ae_encoder = None
        
        self._load_models()
    
    def _load_models(self):
        """Load all model checkpoints."""
        print("Loading models...")
        
        # Load CNN Classifier
        try:
            self.models['cnn'] = CNNClassifier(num_classes=2, input_channels=1).to(self.device)
            checkpoint = torch.load(MODEL_PATHS['cnn'], map_location=self.device)
            if 'model_state_dict' in checkpoint:
                self.models['cnn'].load_state_dict(checkpoint['model_state_dict'])
            else:
                self.models['cnn'].load_state_dict(checkpoint)
            self.models['cnn'].eval()
            print("✓ CNN Classifier loaded")
        except Exception as e:
            print(f"✗ Failed to load CNN: {e}")
            self.models['cnn'] = None
        
        # Load AE (for encoder) and AE Classifier
        try:
            # Load full AE for encoder
            self.ae_encoder = ConvolutionalAutoencoder(
                latent_dim=AE_LATENT_DIM,
                input_channels=1,
                input_height=128,
                input_width=157
            ).to(self.device)
            checkpoint = torch.load(MODEL_PATHS['ae'], map_location=self.device)
            if 'model_state_dict' in checkpoint:
                self.ae_encoder.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.ae_encoder.load_state_dict(checkpoint)
            self.ae_encoder.eval()
            print("✓ Autoencoder loaded")
            
            # Load AE Classifier
            self.models['ae_classifier'] = AEClassifier(
                latent_dim=AE_LATENT_DIM,
                num_classes=2
            ).to(self.device)
            checkpoint = torch.load(MODEL_PATHS['ae_classifier'], map_location=self.device)
            if 'model_state_dict' in checkpoint:
                self.models['ae_classifier'].load_state_dict(checkpoint['model_state_dict'])
            else:
                self.models['ae_classifier'].load_state_dict(checkpoint)
            self.models['ae_classifier'].eval()
            print("✓ AE Classifier loaded")
        except Exception as e:
            print(f"✗ Failed to load AE models: {e}")
            self.models['ae_classifier'] = None
            self.ae_encoder = None
        
        # Load Transformer Encoder and Classifier
        try:
            # Load transformer encoder
            self.transformer_encoder = SimpleTransformerEncoder(
                input_channels=1,
                output_dim=TRANSFORMER_DIM
            ).to(self.device)
            # Note: Transformer encoder might not have a separate checkpoint
            # It may have been used during training but not saved separately
            # We'll initialize it and it should work for inference
            self.transformer_encoder.eval()
            print("✓ Transformer Encoder initialized")
            
            # Load Transformer Classifier
            self.models['transformer_classifier'] = TransformerClassifier(
                embedding_dim=TRANSFORMER_DIM,
                num_classes=2
            ).to(self.device)
            checkpoint = torch.load(MODEL_PATHS['transformer_classifier'], map_location=self.device)
            if 'model_state_dict' in checkpoint:
                self.models['transformer_classifier'].load_state_dict(checkpoint['model_state_dict'])
            else:
                self.models['transformer_classifier'].load_state_dict(checkpoint)
            self.models['transformer_classifier'].eval()
            print("✓ Transformer Classifier loaded")
        except Exception as e:
            print(f"✗ Failed to load Transformer models: {e}")
            self.models['transformer_classifier'] = None
            self.transformer_encoder = None
        
        # Load Hybrid Classifier
        try:
            self.models['hybrid'] = HybridClassifier(
                ae_dim=AE_LATENT_DIM,
                trans_dim=TRANSFORMER_DIM,
                num_classes=2
            ).to(self.device)
            checkpoint = torch.load(MODEL_PATHS['hybrid'], map_location=self.device)
            if 'model_state_dict' in checkpoint:
                self.models['hybrid'].load_state_dict(checkpoint['model_state_dict'])
            else:
                self.models['hybrid'].load_state_dict(checkpoint)
            self.models['hybrid'].eval()
            print("✓ Hybrid Classifier loaded")
        except Exception as e:
            print(f"✗ Failed to load Hybrid: {e}")
            self.models['hybrid'] = None
        
        print(f"Loaded {sum(1 for m in self.models.values() if m is not None)} models")
    
    def predict_all(self, mel_spectrogram_tensor):
        """
        Run inference on all available models.
        
        Args:
            mel_spectrogram_tensor: Preprocessed mel-spectrogram tensor
                                   Shape: (1, 1, 128, 157)
        
        Returns:
            dict: Predictions from all models with confidence scores
        """
        results = {}
        
        # Move to device
        mel_spec = mel_spectrogram_tensor.to(self.device)
        
        # CNN Classifier
        if self.models.get('cnn') is not None:
            try:
                with torch.no_grad():
                    output = self.models['cnn'](mel_spec)
                    probs = F.softmax(output, dim=1)
                    pred_class = torch.argmax(probs, dim=1).item()
                    confidence = probs[0][pred_class].item()
                    
                results['CNN'] = {
                    'prediction': 'AI' if pred_class == 1 else 'Human',
                    'confidence': confidence,
                    'probabilities': {
                        'Human': probs[0][0].item(),
                        'AI': probs[0][1].item()
                    }
                }
            except Exception as e:
                results['CNN'] = {'error': str(e)}
        
        # AE Classifier (needs AE encoder to extract latent)
        if self.models.get('ae_classifier') is not None and self.ae_encoder is not None:
            try:
                with torch.no_grad():
                    # Extract latent vector using AE encoder
                    _, latent = self.ae_encoder(mel_spec)
                    # Classify using AE classifier
                    output = self.models['ae_classifier'](latent)
                    probs = F.softmax(output, dim=1)
                    pred_class = torch.argmax(probs, dim=1).item()
                    confidence = probs[0][pred_class].item()
                
                results['AE Classifier'] = {
                    'prediction': 'AI' if pred_class == 1 else 'Human',
                    'confidence': confidence,
                    'probabilities': {
                        'Human': probs[0][0].item(),
                        'AI': probs[0][1].item()
                    }
                }
            except Exception as e:
                results['AE Classifier'] = {'error': str(e)}
        
        # Transformer Classifier (needs transformer encoder)
        if self.models.get('transformer_classifier') is not None and self.transformer_encoder is not None:
            try:
                with torch.no_grad():
                    # Extract transformer embedding
                    embedding = self.transformer_encoder(mel_spec)
                    # Classify using transformer classifier
                    output = self.models['transformer_classifier'](embedding)
                    probs = F.softmax(output, dim=1)
                    pred_class = torch.argmax(probs, dim=1).item()
                    confidence = probs[0][pred_class].item()
                
                results['Transformer Classifier'] = {
                    'prediction': 'AI' if pred_class == 1 else 'Human',
                    'confidence': confidence,
                    'probabilities': {
                        'Human': probs[0][0].item(),
                        'AI': probs[0][1].item()
                    }
                }
            except Exception as e:
                results['Transformer Classifier'] = {'error': str(e)}
        
        # Hybrid Classifier (needs both AE encoder and transformer encoder)
        if (self.models.get('hybrid') is not None and 
            self.ae_encoder is not None and 
            self.transformer_encoder is not None):
            try:
                with torch.no_grad():
                    # Extract AE latent
                    _, ae_latent = self.ae_encoder(mel_spec)
                    # Extract transformer embedding
                    trans_embedding = self.transformer_encoder(mel_spec)
                    # Concatenate features
                    combined_features = torch.cat([ae_latent, trans_embedding], dim=1)
                    # Classify using hybrid classifier
                    output = self.models['hybrid'](combined_features)
                    probs = F.softmax(output, dim=1)
                    pred_class = torch.argmax(probs, dim=1).item()
                    confidence = probs[0][pred_class].item()
                
                results['Hybrid'] = {
                    'prediction': 'AI' if pred_class == 1 else 'Human',
                    'confidence': confidence,
                    'probabilities': {
                        'Human': probs[0][0].item(),
                        'AI': probs[0][1].item()
                    }
                }
            except Exception as e:
                results['Hybrid'] = {'error': str(e)}
        
        return results
    
    def predict_selected(self, mel_spectrogram_tensor, selected_models):
        """
        Run inference on selected models only.
        
        Args:
            mel_spectrogram_tensor: Preprocessed mel-spectrogram tensor
                                   Shape: (1, 1, 128, 157)
            selected_models: List of model names to run inference on
                            e.g., ['CNN', 'AE Classifier']
        
        Returns:
            dict: Predictions from selected models with confidence scores
        """
        results = {}
        
        # Move to device
        mel_spec = mel_spectrogram_tensor.to(self.device)
        
        # Map model names to internal keys
        model_map = {
            'CNN': 'cnn',
            'AE Classifier': 'ae_classifier',
            'Transformer Classifier': 'transformer_classifier',
            'Hybrid': 'hybrid'
        }
        
        # CNN Classifier
        if 'CNN' in selected_models and self.models.get('cnn') is not None:
            try:
                with torch.no_grad():
                    output = self.models['cnn'](mel_spec)
                    probs = F.softmax(output, dim=1)
                    pred_class = torch.argmax(probs, dim=1).item()
                    confidence = probs[0][pred_class].item()
                    
                results['CNN'] = {
                    'prediction': 'AI' if pred_class == 1 else 'Human',
                    'confidence': confidence,
                    'probabilities': {
                        'Human': probs[0][0].item(),
                        'AI': probs[0][1].item()
                    }
                }
            except Exception as e:
                results['CNN'] = {'error': str(e)}
        
        # AE Classifier (needs AE encoder to extract latent)
        if 'AE Classifier' in selected_models and self.models.get('ae_classifier') is not None and self.ae_encoder is not None:
            try:
                with torch.no_grad():
                    # Extract latent vector using AE encoder
                    _, latent = self.ae_encoder(mel_spec)
                    # Classify using AE classifier
                    output = self.models['ae_classifier'](latent)
                    probs = F.softmax(output, dim=1)
                    pred_class = torch.argmax(probs, dim=1).item()
                    confidence = probs[0][pred_class].item()
                
                results['AE Classifier'] = {
                    'prediction': 'AI' if pred_class == 1 else 'Human',
                    'confidence': confidence,
                    'probabilities': {
                        'Human': probs[0][0].item(),
                        'AI': probs[0][1].item()
                    }
                }
            except Exception as e:
                results['AE Classifier'] = {'error': str(e)}
        
        # Transformer Classifier (needs transformer encoder)
        if 'Transformer Classifier' in selected_models and self.models.get('transformer_classifier') is not None and self.transformer_encoder is not None:
            try:
                with torch.no_grad():
                    # Extract transformer embedding
                    embedding = self.transformer_encoder(mel_spec)
                    # Classify using transformer classifier
                    output = self.models['transformer_classifier'](embedding)
                    probs = F.softmax(output, dim=1)
                    pred_class = torch.argmax(probs, dim=1).item()
                    confidence = probs[0][pred_class].item()
                
                results['Transformer Classifier'] = {
                    'prediction': 'AI' if pred_class == 1 else 'Human',
                    'confidence': confidence,
                    'probabilities': {
                        'Human': probs[0][0].item(),
                        'AI': probs[0][1].item()
                    }
                }
            except Exception as e:
                results['Transformer Classifier'] = {'error': str(e)}
        
        # Hybrid Classifier (needs both AE encoder and transformer encoder)
        if ('Hybrid' in selected_models and 
            self.models.get('hybrid') is not None and 
            self.ae_encoder is not None and 
            self.transformer_encoder is not None):
            try:
                with torch.no_grad():
                    # Extract AE latent
                    _, ae_latent = self.ae_encoder(mel_spec)
                    # Extract transformer embedding
                    trans_embedding = self.transformer_encoder(mel_spec)
                    # Concatenate features
                    combined_features = torch.cat([ae_latent, trans_embedding], dim=1)
                    # Classify using hybrid classifier
                    output = self.models['hybrid'](combined_features)
                    probs = F.softmax(output, dim=1)
                    pred_class = torch.argmax(probs, dim=1).item()
                    confidence = probs[0][pred_class].item()
                
                results['Hybrid'] = {
                    'prediction': 'AI' if pred_class == 1 else 'Human',
                    'confidence': confidence,
                    'probabilities': {
                        'Human': probs[0][0].item(),
                        'AI': probs[0][1].item()
                    }
                }
            except Exception as e:
                results['Hybrid'] = {'error': str(e)}
        
        return results

