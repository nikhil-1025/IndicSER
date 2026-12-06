import torchaudio
import pandas as pd

import soundfile as sf
import torch



df = pd.read_csv("data\\kai_splits\\kai_metadata.csv")
emotions = ['happy', 'sad', 'surprised', 'angry']

for i in range(df.shape[0]):
	file = f"data\\raw_kai\\{df.iloc[i, 0]}"
	signal, sr = sf.read(file,dtype="float32")

	total_samples = len(signal)
	chunk = total_samples//4

	for j in range(4):
		if(j==2):
			continue
		save_signal = signal[j*chunk:(j+1)*chunk]
		save_path = f"data\\raw_kai\\{df.iloc[i, 0][:-4]}_{emotions[j]}.wav"

		# sf.write(save_path, save_signal, sr)
		print(f"saved:{save_path} ({len(save_signal)/sr:.2f} sec)")
