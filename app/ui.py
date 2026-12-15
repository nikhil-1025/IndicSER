import pandas as pd
import streamlit as st
import requests
import os

API_URL = st.secrets.get("API_URL", os.getenv("API_URL", "http://127.0.0.1:8000"))
st.set_page_config(page_title="Indic Voice Sentiment AI", layout="wide")
st.title("🎙️Indic Voice Sentiment & Call-Routing AI")
st.markdown("Dual-Branch PyTorch Pipeline: **Custom CNN-BiLSTM-Attention (SER)** + **Faster-Whisper (ASR)**")

# allow user either to record live audio via microphone or upload an existing .wav file
audio_file = st.audio_input("Record your voice (Indian English)") or st.file_uploader("Or upload a .wav file", type=[".wav"])

if(audio_file is not None):
    # an interacrive audio player so the user can listen back to their recording/upload
    st.audio(audio_file)

    # create a primary action button to trigger the backend analysis
    if(st.button("Analyze Voice & Route Call", type="primary")):
        # show a loading spinner while FastAPI server runs faster-whisper and the custm PyTorch model
        with st.spinner("Running PyTorch Acoustic & Transcription Pipeline..."):
            response = requests.post(f"{API_URL}/analyze", files={"file": ("audio.wav", audio_file.getvalue(), "audio/wav")})
            if(response.status_code == 200):
                try:
                    data = response.json()
                except requests.exceptions.JSONDecodeError:
                    st.error("Server did not return Json:")
                    st.code(response.text[:500])
            else:
                st.error(f"Backend Error {response.status_code}")
                st.code(response.text[:500])

        #split the results area into two equal side-by-side columns
        col1, col2 = st.columns(2)

        # left col: display speech-to-text transcript and call-routing decision
        with col1:
            st.subheader("📝 Transcribed Speech (Faster-Whisper)")
            # show the transcribed English text inside an info box (or a fallback message if silent)
            st.info(data["transcript"] or "*[No Speech detected]*")

            st.subheader("🚦 Automated Call-Center Routing")
            # highlight the recommended call-center action and pripority tier inside a green success banner
            st.success(f"**Action:** {data['routing']['action']} | **Priority:** {data['routing']['priority']}")
            # display the explanation behind the routing rule in samller caption text
            st.caption(data["routing"]["reason"])

        # right col: display detetced emotion and probability distribution chart
        with col2:
            # show the top predicted emotion in uppercase alongside its percentage confidence score
            st.subheader(f"🎭 Detected Emotion: **{data['emotion'].upper()}** ({data['confidence']*100:.1f}%)")

            # convert the probabilities dictionary into a pandas DataFrame indexed by emotion name
            prob_df = pd.DataFrame.from_dict(data["probabilities"], orient="index", columns=["Probability"])

            # Render an interactive bar chart comparing the predicted probabilities across all 4 emotions
            st.bar_chart(prob_df)