"""
Audio preprocessing module for extracting mel-spectrograms.
Matches the preprocessing logic from the training notebook.
"""

import numpy as np
import librosa
import warnings
warnings.filterwarnings('ignore')


# Configuration constants (matching training notebook)
SAMPLE_RATE = 16000
DURATION = 5.0
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512


def extract_mel_spectrogram(audio_path, target_sr=SAMPLE_RATE, duration=DURATION, 
                            n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH):
    """
    Extract mel-spectrogram from audio file.
    
    Args:
        audio_path: Path to audio file (str or file-like object)
        target_sr: Target sample rate (Hz)
        duration: Target duration (seconds)
        n_mels: Number of mel bands
        n_fft: FFT window size
        hop_length: Hop length for STFT
    
    Returns:
        mel_spec: Mel-spectrogram (n_mels, time_steps) as numpy array
                  Returns None if processing fails
    """
    try:
        # Load audio
        audio, sr = librosa.load(audio_path, sr=target_sr, duration=duration)
        
        # Pad or trim to exact duration
        target_length = int(target_sr * duration)
        if len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)), mode='constant')
        else:
            audio = audio[:target_length]
        
        # Extract mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=target_sr,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length
        )
        
        # Convert to log scale (dB)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec_db
        
    except Exception as e:
        print(f"Error processing audio: {e}")
        return None


def preprocess_audio_for_inference(audio_path):
    """
    Preprocess audio file for model inference.
    Converts mel-spectrogram to tensor format expected by models.
    
    Args:
        audio_path: Path to audio file
        
    Returns:
        tensor: Preprocessed mel-spectrogram as torch.Tensor with shape (1, 1, 128, 157)
                Returns None if processing fails
    """
    import torch
    
    mel_spec = extract_mel_spectrogram(audio_path)
    if mel_spec is None:
        return None
    
    # Normalize to [-1, 1] range (matching training preprocessing)
    mel_spec = mel_spec / np.abs(mel_spec).max() if np.abs(mel_spec).max() > 0 else mel_spec
    
    # Convert to tensor and add batch and channel dimensions
    # Shape: (n_mels, time_steps) -> (1, 1, n_mels, time_steps)
    mel_spec_tensor = torch.FloatTensor(mel_spec).unsqueeze(0).unsqueeze(0)
    
    return mel_spec_tensor


