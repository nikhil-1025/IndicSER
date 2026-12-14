import os
# For copying uploaded file streams to temporary disk storage
import shutil
# For safely creating temporary .wav files during API requests
import tempfile
import torch
import torchaudio
import torch.nn.functional as F
#FastAPI framework and classes for handling multipart file uploads
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware


from src.feature_extraction import AcousticFeatureExtraction, IDX_TO_EMOTION
from src.emotion_model import SERModel
from src.asr_engine import IndianEnglishASR
from src.router import route_customer_call

app = FastAPI(title = "Indic voice sentiment & Call-Routing API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

extractor = AcousticFeatureExtraction()
ser_model = SERModel(num_classes=4).to(device)
ser_model.load_state_dict(torch.load("checkpoints/best_ser.pth", map_location=device))
ser_model.eval() # set the model to evaluation mode(disables Dropout and freezes BatchNorm for deterministic prediction)
asr_engine = IndianEnglishASR(model_size="small")

# define a POST endpoint at '/analyze' that accepts on uploaded audio file
@app.post("/analyze")
async def analyze_audio(file: UploadFile=File(...)):
    # create a temporary .wav file on disk because torchaudio and faster-whisper read from file paths
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        # copy the incoming uploaded file stream into the temporary file
        shutil.copyfileobj(file.file, tmp)
        # save the temporary file path so we can pass it to both models and delete it afterward
        tmp_path = tmp.name

    try:
        # Branch A: Transcript the spoken audio file English text using faster_whisper
        transcript = asr_engine.transcribe(tmp_path)

        # Branch B: 3-channel acoustic features (without SpecAugment), add batch dimension, and move to device
        signal, sr  = torchaudio.load(tmp_path)
        features = extractor(signal, sr, is_train=False).unsqueeze(0).to(device)

        with torch.no_grad():
            probs = F.softmax(ser_model(features), dim=1).squeeze(0).cpu().numpy()

        # find index of highest predicted probability
        pred_idx = int(probs.argmax())

        emotion = IDX_TO_EMOTION[pred_idx]

        confidence = float(probs[pred_idx]) # confidence = highest probability score

        # dict mapping of all 4emotions with their rounded praobability scores
        prob_dict = {IDX_TO_EMOTION[i]:round(float(probs[i]),4) for i in range(4)}

        # combine the transcript, detected emotion, and confidence to determine the call-center routing action
        routing = route_customer_call(transcript, emotion, confidence)

        return {
            "transcript": transcript,
            "emotion": emotion,
            "confidence": confidence,
            "probabilities": prob_dict,
            "routing": routing
        }

    finally:
        # always delete temporary .wav file from disk, even if an error occurs during inference
        os.remove(tmp_path)