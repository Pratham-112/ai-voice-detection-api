import numpy as np
import librosa

def extract_quality_features(audio, sr):
    """
    Extract explainable low-level quality features.
    These are language-agnostic.
    """
    try:
        zcr = np.mean(librosa.feature.zero_crossing_rate(audio))
        rms = np.mean(librosa.feature.rms(y=audio))
        spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))

        return {
            "zcr": float(zcr),
            "rms_energy": float(rms),
            "spectral_centroid": float(spectral_centroid)
        }
    except Exception as e:
        # Fallback values if extraction fails (e.g., empty audio)
        return {
            "zcr": 0.0,
            "rms_energy": 0.0,
            "spectral_centroid": 0.0
        }
