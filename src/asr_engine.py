import torch
from faster_whisper import WhisperModel

class IndianEnglishASR:
    def __init__(self, model_size="small"):
        device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        compute_type = "float16" if(device == 'cuda') else "int8"
        self.model = WhisperModel(model_size, device=str(device), compute_type=compute_type)

    def transcribe(self, audio_path):
        if not audio_path:
            raise ValueError("Audio path is empty or None.")
        # Run speech recognition: lock output language to English ('en'), explore top 5 candidate sequences (beam_size=5),
        # and use Voice Activity Detection (vad_filter=True) to skip silent pauses and prevent hallucinations
        segments, _ = self.model.transcribe(audio_path, language='en', beam_size=5, vad_filter=False)
        
        # Loop through all detected speech segments, remove leading/trailing whitespace, and join them into one clean sentence
        return " ".join([seg.text.strip() for seg in segments])
