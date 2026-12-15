import os
import tempfile
import pandas as pd
import streamlit as st
import torch
import torchaudio
import torch.nn.functional as F

from src.feature_extraction import AcousticFeatureExtraction, IDX_TO_EMOTION
from src.emotion_model import SERModel
from src.asr_engine import IndianEnglishASR
from src.router import route_customer_call

st.set_page_config(page_title="Indic Voice Sentiment AI", layout="wide")
st.title("🎙️ Indic Voice Sentiment & Call-Routing AI")
st.markdown("Dual-Branch PyTorch Pipeline: **Custom CNN-BiLSTM-Attention (SER)** + **Faster-Whisper (ASR)**")

# Load models once and cache them across user sessions
@st.cache_resource
def load_pipeline():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = AcousticFeatureExtraction()
    
    ser_model = SERModel(num_classes=4).to(device)
    ser_model.load_state_dict(torch.load("checkpoints/best_ser.pth", map_location=device))
    ser_model.eval()
    
    asr_engine = IndianEnglishASR(model_size="small")
    return device, extractor, ser_model, asr_engine

with st.spinner("Loading AI models into memory (first launch takes ~30 seconds)..."):
    device, extractor, ser_model, asr_engine = load_pipeline()

# Allow user either to record live audio via microphone or upload an existing .wav file
audio_file = st.audio_input("Record your voice (Indian English)") or st.file_uploader("Or upload a .wav file", type=["wav"])

if audio_file is not None:
    st.audio(audio_file)

    if st.button("Analyze Voice & Route Call", type="primary"):
        with st.spinner("Running PyTorch Acoustic & Transcription Pipeline..."):
            # Write audio bytes to a temporary .wav file for torchaudio and faster-whisper
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(audio_file.getvalue())
                tmp_path = tmp.name

            try:
                # Branch A: Transcribe spoken audio using faster-whisper
                transcript = asr_engine.transcribe(tmp_path)

                # Branch B: Extract 3-channel acoustic features and predict emotion
                signal, sr = torchaudio.load(tmp_path)
                features = extractor(signal, sr, is_train=False).unsqueeze(0).to(device)

                with torch.no_grad():
                    probs = F.softmax(ser_model(features), dim=1).squeeze(0).cpu().numpy()

                pred_idx = int(probs.argmax())
                emotion = IDX_TO_EMOTION[pred_idx]
                confidence = float(probs[pred_idx])
                prob_dict = {IDX_TO_EMOTION[i]: round(float(probs[i]), 4) for i in range(4)}

                # Determine call-center routing action
                routing = route_customer_call(transcript, emotion, confidence)

            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        # Split results into two equal side-by-side columns
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📝 Transcribed Speech (Faster-Whisper)")
            st.info(transcript or "*[No Speech detected]*")

            st.subheader("📞 Automated Call-Center Routing")
            st.success(f"**Action:** {routing['action']} | **Priority:** {routing['priority']}")
            st.caption(routing["reason"])

        with col2:
            st.subheader(f"🎭 Detected Emotion: **{emotion.upper()}** ({confidence*100:.1f}%)")
            prob_df = pd.DataFrame.from_dict(prob_dict, orient="index", columns=["Probability"])
            st.bar_chart(prob_df)
