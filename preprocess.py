import base64
import io
import librosa
import numpy as np

def preprocess_audio(base64_audio, target_sr=16000):
    """
    Phase 1 responsibility:
    - Decode base64 MP3
    - Resample to 16kHz
    - Convert to mono
    Output: waveform (np.ndarray), sample_rate
    """
    try:
        audio_bytes = base64.b64decode(base64_audio)
        audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=target_sr, mono=True)
        # Normalize
        if np.max(np.abs(audio)) > 0:
            audio = audio / (np.max(np.abs(audio)) + 1e-9)
        return audio, target_sr
    except Exception as e:
        raise ValueError(f"Error processing audio: {str(e)}")
