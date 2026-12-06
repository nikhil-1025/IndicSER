import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchaudio
import torchaudio.transforms as T

EMOTION_MAP = {"neutral":0, "happy":1, "sad":2, "angry":3}
IDX_TO_EMOTION = {v:k for k,v in EMOTION_MAP.items()}

class AcousticFeatureExtraction(nn.Module):
    def __init__(self, sample_rate=16000, duration=4.0, n_mels=64):
        super().__init__()
        self.sr = sample_rate
        self.target_len = int(sample_rate*duration)
        self.mel_spec = T.MelSpectrogram(sample_rate=sample_rate, n_fft=1024, hop_length=512, n_mels=n_mels)
        self.to_db = T.AmplitudeToDB(top_db=80)
        self.mfcc = T.MFCC(sample_rate=sample_rate, n_mfcc=n_mels, melkwargs={"n_fft":1024, "hop_length":512, "n_mels":n_mels})
        self.deltas = T.ComputeDeltas()
        self.freq_mask = T.FrequencyMasking(freq_mask_param=8)
        self.time_mask = T.TimeMasking(time_mask_param=16)

    def forward(self, signal, orig_sr, is_train=False):
        if(signal.shape[0] > 1):
            signal = signal.mean(dim=0, keepdim=True)
        if(orig_sr != self.sr):
            Resampler = T.Resample(orig_sr, self.sr)
            signal = Resampler(signal)
        signal = signal/(signal.abs().max() + 1e-8)

        # Pad or center-crop to exact 4.0 seconds (64,000 samples
        if(signal.shape[1] < self.target_len):
            padding = self.target_len - signal.shape[1]
            signal = F.pad(signal, (0, padding))
        if(signal.shape[1] > self.target_len):
            crop = signal.shape[1] - self.target_len
            start = crop//2
            signal = signal[: , start:start+self.target_len]

        log_mel = self.to_db(self.mel_spec(signal))
        mfcc = self.mfcc(signal)
        delta_mfcc = self.deltas(mfcc)

        features = torch.cat([log_mel, mfcc, delta_mfcc], dim=0) # [3, 64, 126]
        features = (features - features.mean(dim=(1,2), keepdim=True)) / (features.std(dim=(1,2), keepdim=True) + 1e-8)

        if is_train:
            features = self.time_mask(self.freq_mask(features))

        return features


class IndicEmotionDataset(Dataset):
    def __init__(self, csv_file, is_train=False):
        super().__init__()
        self.df = pd.read_csv(csv_file)
        self.is_train = is_train
        self.extractor = AcousticFeatureExtraction()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        signal, sr = torchaudio.load(row["file_name"])
        return self.extractor(signal, sr, is_train=self.is_train), torch.tensor(EMOTION_MAP[row["emotional_tones"]], dtype=torch.long)