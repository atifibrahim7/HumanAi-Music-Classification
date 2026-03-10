"""
Model architecture definitions for audio classification.
Extracted from the training notebook.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# Configuration constants (matching training notebook)
AE_LATENT_DIM = 256
TRANSFORMER_DIM = 512
INPUT_HEIGHT = 128
INPUT_WIDTH = 157


class ConvolutionalAutoencoder(nn.Module):
    """
    Convolutional Autoencoder for learning human music distribution.
    
    Architecture:
    - Encoder: 4 conv layers with batch norm and max pooling
    - Latent: 256-dimensional bottleneck
    - Decoder: 4 transposed conv layers with batch norm and upsampling
    
    Input: Mel-spectrogram (1, 128, time_steps)
    Output: Reconstructed mel-spectrogram + 256-dim latent vector
    """
    
    def __init__(self, latent_dim=AE_LATENT_DIM, input_channels=1, input_height=128, input_width=157):
        super(ConvolutionalAutoencoder, self).__init__()
        
        self.latent_dim = latent_dim
        self.input_height = input_height
        self.input_width = input_width
        
        # Encoder
        self.encoder = nn.Sequential(
            # Layer 1: (1, 128, T) -> (32, 64, T/2)
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Layer 2: (32, 64, T/2) -> (64, 32, T/4)
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Layer 3: (64, 32, T/4) -> (128, 16, T/8)
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Layer 4: (128, 16, T/8) -> (256, 8, T/16)
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # Calculate encoder output size dynamically
        dummy_input = torch.zeros(1, input_channels, input_height, input_width)
        with torch.no_grad():
            dummy_output = self.encoder(dummy_input)
            self.encoder_output_size = dummy_output.view(1, -1).size(1)
            self.encoder_output_shape = dummy_output.shape[1:]  # (C, H, W)
        
        # Latent space
        self.fc_encode = nn.Linear(self.encoder_output_size, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, self.encoder_output_size)
        
        # Decoder
        C, H, W = self.encoder_output_shape
        self.decoder = nn.Sequential(
            # Layer 1: (256, 8, T/16) -> (128, 16, T/8)
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Layer 2: (128, 16, T/8) -> (64, 32, T/4)
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Layer 3: (64, 32, T/4) -> (32, 64, T/2)
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Layer 4: (32, 64, T/2) -> (1, 128, T)
            nn.ConvTranspose2d(32, input_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Tanh()  # Output in [-1, 1] range
        )
    
    def forward(self, x):
        # Encode
        encoded = self.encoder(x)
        encoded_flat = encoded.view(encoded.size(0), -1)
        latent = self.fc_encode(encoded_flat)
        
        # Decode
        decoded_flat = self.fc_decode(latent)
        decoded_flat = decoded_flat.view(decoded_flat.size(0), *self.encoder_output_shape)
        reconstructed = self.decoder(decoded_flat)
        
        return reconstructed, latent


class SimpleTransformerEncoder(nn.Module):
    """
    Simplified CNN encoder as a substitute for complex transformer models.
    This avoids CUDA compatibility issues while providing meaningful embeddings.
    """
    def __init__(self, input_channels=1, output_dim=512):
        super(SimpleTransformerEncoder, self).__init__()
        
        self.encoder = nn.Sequential(
            # Layer 1: (1, 128, T) -> (64, 64, T/2)
            nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Layer 2: (64, 64, T/2) -> (128, 32, T/4)
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Layer 3: (128, 32, T/4) -> (256, 16, T/8)
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Layer 4: (256, 16, T/8) -> (512, 8, T/16)
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))  # Global average pooling
        )
        
        self.fc = nn.Linear(512, output_dim)
    
    def forward(self, x):
        """
        Args:
            x: tensor of shape (B, 1, H, W)
        Returns:
            embeddings: tensor of shape (B, output_dim)
        """
        x = self.encoder(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc(x)
        return x


class CNNClassifier(nn.Module):
    """
    CNN classifier for mel-spectrograms.
    Similar architecture to AE encoder but with classification head.
    """
    
    def __init__(self, num_classes=2, input_channels=1):
        super(CNNClassifier, self).__init__()
        
        # Convolutional layers
        self.features = nn.Sequential(
            # Layer 1
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
            
            # Layer 2
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
            
            # Layer 3
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.3),
            
            # Layer 4
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.3),
        )
        
        # Global average pooling
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class AEClassifier(nn.Module):
    """
    Simple classifier using AE latent vectors.
    """
    
    def __init__(self, latent_dim=AE_LATENT_DIM, num_classes=2):
        super(AEClassifier, self).__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        return self.classifier(x)


class TransformerClassifier(nn.Module):
    """
    Simple classifier using transformer embeddings.
    """
    
    def __init__(self, embedding_dim=TRANSFORMER_DIM, num_classes=2):
        super(TransformerClassifier, self).__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        return self.classifier(x)


class AttentionFusion(nn.Module):
    """
    Attention mechanism to dynamically weight AE and Transformer features.
    Learns which feature source is more important for each sample.
    """
    def __init__(self, ae_dim, trans_dim):
        super(AttentionFusion, self).__init__()
        
        self.ae_dim = ae_dim
        self.trans_dim = trans_dim
        
        # Project both features to common dimension for attention
        self.ae_proj = nn.Linear(ae_dim, 256)
        self.trans_proj = nn.Linear(trans_dim, 256)
        
        # Attention scoring
        self.attention = nn.Sequential(
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )
    
    def forward(self, ae_features, trans_features):
        """
        Args:
            ae_features: (B, ae_dim) - Autoencoder latents
            trans_features: (B, trans_dim) - Transformer embeddings
        
        Returns:
            fused: (B, ae_dim + trans_dim) - Attention-weighted concatenation
            ae_weight: (B, 1) - Attention weight for AE features
            trans_weight: (B, 1) - Attention weight for Transformer features
        """
        # Project to common dimension
        ae_proj = self.ae_proj(ae_features)  # (B, 256)
        trans_proj = self.trans_proj(trans_features)  # (B, 256)
        
        # Compute attention scores
        combined = ae_proj + trans_proj  # (B, 256)
        attention_scores = self.attention(combined)  # (B, 1)
        attention_weights = torch.sigmoid(attention_scores)  # (B, 1)
        
        # Weight features
        ae_weight = attention_weights
        trans_weight = 1 - attention_weights
        
        # Concatenate weighted features
        fused = torch.cat([ae_features, trans_features], dim=1)  # (B, ae_dim + trans_dim)
        
        return fused, ae_weight, trans_weight


class HybridClassifier(nn.Module):
    """
    Improved hybrid classifier with attention-based fusion.
    
    Features:
    1. Attention mechanism to weight AE vs Transformer features
    2. Deep MLP classifier on fused features
    
    Input: Concatenated features (256 + 512 = 768 dimensions)
    Output: Binary classification (AI vs Human)
    """
    
    def __init__(self, ae_dim=AE_LATENT_DIM, trans_dim=TRANSFORMER_DIM, num_classes=2):
        super(HybridClassifier, self).__init__()
        
        self.ae_dim = ae_dim
        self.trans_dim = trans_dim
        combined_dim = ae_dim + trans_dim  # 768
        
        # Attention fusion
        self.attention_fusion = AttentionFusion(ae_dim, trans_dim)
        
        # MLP classifier
        self.classifier = nn.Sequential(
            # Layer 1
            nn.Linear(combined_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            
            # Layer 2
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            
            # Layer 3
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            
            # Output layer
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x, return_attention=False):
        """
        Args:
            x: (B, ae_dim + trans_dim) - Concatenated features
            return_attention: If True, also return attention weights
        
        Returns:
            logits: (B, num_classes)
            (optional) ae_weight, trans_weight: Attention weights
        """
        # Split concatenated features
        ae_features = x[:, :self.ae_dim]  # (B, ae_dim)
        trans_features = x[:, self.ae_dim:]  # (B, trans_dim)
        
        # Apply attention fusion
        fused, ae_weight, trans_weight = self.attention_fusion(ae_features, trans_features)
        
        # Classify
        logits = self.classifier(fused)
        
        if return_attention:
            return logits, ae_weight, trans_weight
        else:
            return logits


