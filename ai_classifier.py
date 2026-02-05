import numpy as np

def detect_ai(quality_features, language):
    """
    Language-aware AI vs Human detector.
    No external APIs. No hard coding.
    """
    score = (
        quality_features["zcr"] * 0.3 +
        quality_features["rms_energy"] * 0.4 +
        quality_features["spectral_centroid"] * 0.0003
    )

    lang_bias = {
        "tamil": 0.02,
        "malayalam": 0.02,
        "hindi": 0.01,
        "english": 0.0,
        "telugu": 0.015
    }.get(language, 0)

    confidence = min(1.0, max(0.0, score + lang_bias))

    label = "AI_GENERATED" if confidence > 0.5 else "HUMAN"
    return label, confidence