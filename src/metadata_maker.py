import pandas as pd

kai = "data\\kai_splits"
mandeley = "data\\mandeley_data"

emotions = ['angry', 'happy', 'neutral', 'sad']

df_kai_meta = pd.read_csv("data\\kai_splits\\kai_metadata.csv")
mandeley_n_items = [510, 678, 525, 528]

kai_paths = []
kai_emotions = []
mandeley_paths = []
mandeley_emotions = []
source = []

for i in range(df_kai_meta.shape[0]):
    for j in range(len(emotions)):
        if(j!=2):
            path = f"{kai}\\{df_kai_meta.iloc[i, 0][:-4]}_{emotions[j]}.wav"
            kai_paths.append(path)

for i in range(16):
    kai_emotions.extend(['angry', 'happy', 'sad'])


for i in range(len(mandeley_n_items)):
    for j in range(1, mandeley_n_items[i]+1):
        if(j<10):
            path = f"{mandeley}\\{emotions[i]}_00{j}.wav"
            mandeley_paths.append(path)
        elif(10<=j<=99):
            path = f"{mandeley}\\{emotions[i]}_0{j}.wav"
            mandeley_paths.append(path)
        else:
            path = f"{mandeley}\\{emotions[i]}_{j}.wav"
            mandeley_paths.append(path)

for i in range(len(emotions)):
    for j in range(mandeley_n_items[i]):
        mandeley_emotions.append(emotions[i])

file_name = kai_paths + mandeley_paths
emotional_tones = kai_emotions + mandeley_emotions

for i in range(len(kai_paths)):
    source.append("kai")
for i in range(len(mandeley_paths)):
    source.append("mandeley")


metadata = {"file_name":file_name, "emotional_tones":emotional_tones, "source":source}

metadata_df = pd.DataFrame(metadata)
metadata_df.to_csv("data\\metadata.csv", index=False)

print("metadata saved successfully !!!!!")