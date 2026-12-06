import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from feature_extraction import IndicEmotionDataset, EMOTION_MAP
from emotion_model import SERModel

def train(epochs=45, batch_size=32, lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_ds = IndicEmotionDataset("data/train_val_metadata/train_metadata.csv", is_train=True)
    val_ds = IndicEmotionDataset("data/train_val_metadata/val_metadata.csv")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=True)

    y_indices = pd.read_csv("data/train_val_metadata/train_metadata.csv")["emotional_tones"].map(EMOTION_MAP).values

    # Compute inverse-frequency class weights so rare classes (like 'neutral') get higher penalty weights
    weights = compute_class_weight("balanced", classes=np.unique(y_indices), y=y_indices)

    # Define Cross-Entropy Loss with class weights and label smoothing (0.1 prevents overconfident predictions)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float).to(device), label_smoothing=0.1)

    model = SERModel(num_classes=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    # Smoothly decay the learning rate following a cosine curve from 1e-3 down to 1e-5 over all epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_f1=0.0

    for epoch in range(1, epochs+1):
       model.train()
       for x, y in train_loader:
           x, y = x.to(device), y.to(device)
           
           optimizer.zero_grad()
           pred = model(x)
           loss = criterion(pred, y)
           loss.backward()
           # Clip gradient norms to max 1.0 to prevent exploding gradients inside the BiLSTM layers
           torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
           optimizer.step()
       scheduler.step()

        # Switch model to evaluation mode (disables Dropout and freezes BatchNorm statistics)
       model.eval()
       preds, targets = [], []
       with torch.no_grad():
        for x, y in val_loader:
               x = x.to(device)
               # (next 3-statements of code)Predict class index with highest logit score, move back to CPU, and store predictions
               prediction = model(x)
               high_logit_score = torch.argmax(prediction, dim=1)
               preds.extend(high_logit_score.cpu().numpy())

               # Store ground-truth validation labels
               targets.extend(y.numpy())


       # Compute Macro F1-Score (unweighted average F1 across all 4 emotion classes)
       val_f1 = f1_score(targets, preds, average='macro')
       print(f"Eopch {epoch:02d}/{epochs} | Val Macro_F1: {val_f1:.4f}")

       # Save model weights if current epoch outperforms previous best validation F1-score
       if(val_f1 > best_f1):
            best_f1 = val_f1
            torch.save(model.state_dict(), "checkpoints/best_ser.pth")


if(__name__ == "__main__"):
    train()