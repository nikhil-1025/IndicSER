import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data\\metadata.csv")
x = df.drop("emotional_tones", axis=1)
y = df["emotional_tones"]

# train & test split
x_train, x_temp, y_train, y_temp = train_test_split(x, y, test_size=0.3, stratify=y, random_state=42)

# train & val split
x_test, x_val, y_test, y_val = train_test_split(x_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

train_df = pd.concat([x_train, y_train], axis = 1)
val_df = pd.concat([x_val, y_val], axis = 1)
test_df = pd.concat([x_test, y_test], axis = 1)

train_df.to_csv("data\\train_val_metadata\\train_metadata.csv")
val_df.to_csv("data\\train_val_metadata\\val_metadata.csv")
val_df.to_csv("data\\train_val_metadata\\test_metadata.csv")

print("train_val_splits performed successfully !!!!!")