from fastapi import FastAPI, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
import logging
import traceback

from preprocess import preprocess_audio
from quality_features import extract_quality_features
from language_model import detect_language
from ai_classifier import detect_ai

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Voice Detection API")

# Security Configuration
API_KEY = "VOICE_DETECTION_SECRET_KEY_2026"
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

async def get_api_key(api_key_header: str = Security(api_key_header)):
    if api_key_header == API_KEY:
        return api_key_header
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Could not validate credentials",
    )

class AudioRequest(BaseModel):
    audio: str  # Base64 encoded MP3

class PredictionResponse(BaseModel):
    classification: str
    confidence: float
    explanation: str

@app.post("/detect", response_model=PredictionResponse, dependencies=[Security(get_api_key)])
async def detect_voice(request: AudioRequest):
    try:
        # Step 1: Preprocess
        logger.info("Received request, starting preprocessing...")
        audio, sr = preprocess_audio(request.audio)
        
        # Step 2: Extract Features
        logger.info("Extracting features...")
        features = extract_quality_features(audio, sr)
        
        # Step 3: Detect Language
        logger.info("Detecting language...")
        language = detect_language(audio, sr)
        
        # Step 4: Classify
        logger.info(f"Classifying for language: {language}")
        label, confidence = detect_ai(features, language)
        
        explanation = (
            f"Detected {language.title()} language. "
            f"Analysis based on ZCR ({features['zcr']:.2f}) and "
            f"Spectal Centroid ({features['spectral_centroid']:.2f}). "
            f"Confidence: {confidence:.2f}"
        )

        return {
            "classification": label,
            "confidence": confidence,
            "explanation": explanation
        }

    except Exception as e:
        logger.error(f"Error processing request: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def health_check():
    return {"status": "ok", "message": "AI Voice Detection API is running"}
