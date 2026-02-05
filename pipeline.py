from ai_classifier import detect_ai

def run_phase3(phase1_output, phase2_output):
    label, confidence = detect_ai(
        phase1_output["quality_features"],
        phase2_output["language"]
    )

    return {
        "classification": label,
        "confidence": float(confidence)
    }