import sys
import os
import numpy as np

# Mock librosa to avoid dependency issues if not installed on host
import types
mock_librosa = types.ModuleType("librosa")
mock_librosa.feature = types.ModuleType("feature")
mock_librosa.feature.zero_crossing_rate = lambda y: np.array([0.1])
mock_librosa.feature.rms = lambda y: np.array([0.5])
mock_librosa.feature.spectral_centroid = lambda y, sr: np.array([1000])
mock_librosa.load = lambda io, sr, mono: (np.zeros(16000), 16000)
sys.modules["librosa"] = mock_librosa

# Import our modules
# We need to add the directory to sys.path
sys.path.append(r"c:\Users\Hp\Downloads\phase3_ai_detection (2)")

try:
    from preprocess import preprocess_audio
    from quality_features import extract_quality_features
    from language_model import detect_language
    from ai_classifier import detect_ai
    
    print("Imports successful.")

    # Mock Input
    import base64
    dummy_audio = base64.b64encode(b"dummy mp3 content").decode("utf-8")

    # Step 1
    print("Testing Preprocess...")
    audio, sr = preprocess_audio(dummy_audio)
    print(f"Audio shape: {audio.shape}, SR: {sr}")

    # Step 2
    print("Testing Feature Extraction...")
    features = extract_quality_features(audio, sr)
    print(f"Features: {features}")

    # Step 3
    print("Testing Language Detection...")
    lang = detect_language(audio, sr)
    print(f"Language: {lang}")

    # Step 4
    print("Testing Classifier...")
    label, conf = detect_ai(features, lang)
    print(f"Result: {label}, {conf}")
    
    print("VERIFICATION SUCCESSFUL")

except Exception as e:
    print(f"VERIFICATION FAILED: {e}")
    import traceback
    traceback.print_exc()
