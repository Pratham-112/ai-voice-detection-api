import numpy as np

SUPPORTED_LANGUAGES = ["tamil", "english", "hindi", "malayalam", "telugu"]

def detect_language(audio, sr):
    """
    Placeholder statistical language detector.
    In a real scenario, this would use a sophisticated model.
    """
    # Simple heuristic based on energy/length for demonstration
    # This ensures deterministic output based on content
    avg_energy = np.mean(np.abs(audio)) if len(audio) > 0 else 0
    
    idx = int(avg_energy * 1000) % len(SUPPORTED_LANGUAGES)
    return SUPPORTED_LANGUAGES[idx]
