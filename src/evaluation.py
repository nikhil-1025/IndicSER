import torch
import seaborn as sns
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report
from feature_extraction import IndicEmotionDataset
from emotion_model import SERModel

def evaluate(batch_size=32):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    val_ds = IndicEmotionDataset("data/train_val_metadata/test_metadata.csv")
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=True)

    model = SERModel(num_classes=4).to(device)
    model.load_state_dict(torch.load("checkpoints/best_ser.pth", map_location=device))
    model.eval() # switch model to evaluation mode (disables Dropout and freezes BatchNorm statistics)

    preds, targets = [], []

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            prediction =  model(x)
            high_logit_score_idx = torch.argmax(prediction, dim=1)
            preds.extend(high_logit_score_idx.cpu().numpy())
            targets.extend(y.numpy())

    class_names = ["Neutral", "Happy", "Sad", "Happy"]

    val_f1 = f1_score(targets, preds, average='macro')
    print(f"Validation Macro_F1: {val_f1:.4f}\n")
    print(classification_report(targets, preds))

    # compute confusion_matrix comparing true labels vs. predicted labels
    cm = confusion_matrix(targets, preds)

    # plot the confusion_matrix as a heatmap and save it to 'checkpoints/confusion_matrix.png'
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Emotion")
    plt.ylabel("Actuacl Emotion")
    plt.title("Confusion Matrix (Unseen Indian Speeches)")
    plt.tight_layout()
    plt.savefig("checkpoints/confusion_matrix.png", dpi=300)
    print("Saved confusion matrix plot to checkpoints/confusion_matrix.png")


if(__name__ == "__main__"):
    evaluate()