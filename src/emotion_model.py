import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.Tanh(),
            nn.Linear(hidden_dim//2, 1)
        )

    def forward(self, lstm_out):
        # lstm_out shape: [Barch_size, time_steps(frames), hidden_dim]
        attention_scores = self.attention(lstm_out)
        attention_weights = F.softmax(attention_scores, dim=1)

        # weighted sum of LSTM time representations -> [Batch_size, hidden_dim]
        context_vector = torch.sum(lstm_out*attention_weights, dim=1)

        return context_vector, attention_weights


class SERModel(nn.Module):
    # 2D + BiLSTM + TemporalAttention architecture
    # designed for 3-channel acoustic inputs [Batch_size, 3, 64, 126]
    def __init__(self, num_classes=4, dropout=0.4):
        super().__init__()

        # Block 1: [Batch_size, 3, 64, 126] -> [Batch_size, 32, 32, 126]
        # MaxPool2d((2,1)) pools freequency ONLY so time steps remain intact
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,1))
           )

        # Block2: [Batch_size, 32, 32, 126] -> [Batch_size, 64, 16, 126]
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2,1)),
            nn.Dropout2d(0.2)
        )

        # Block 3: [Batch_size, 64, 16, 126] -> [Batch_size, 128, 8, 126]
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d((2,1)),
            nn.Dropout2d(0.2)
        )

        # Flatten CNN feature size per time step: 128 channels * 8 freq bins = 1024
        cnn_out_features = 128*8

        #2-Layer BiLSTM
        self.lstm = nn.LSTM(
            input_size = cnn_out_features,
            hidden_size = 128,
            num_layers = 2,
            batch_first = True,
            bidirectional = True,
            dropout = 0.3
        )

        # BiLSTM outputs 128 * 2 = 256 features per time step
        self.calc_attention = TemporalAttention(hidden_dim=256)

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )


    def forward(self, x):
        # x shape: [Batch_size, 3, 64, 126]
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x) # [Batch_size, 128, 8, 126]

        # permute & reshape for LSTM: [Batch_size, Time=126, Features=1024]
        b, c, f, t = x.size()
        x = x.permute(0, 3, 1, 2).contiguous().view(b, t, c*f)

        # Temporal sequence modeling
        lstm_out, _ = self.lstm(x) # [Batch_size, 126, 256]

        # Attention pooling
        context, attn_weights = self.calc_attention(lstm_out) # [Batch_size, 256]

        # Final emotion logits
        logits = self.classifier(context) # [Batch_size, num_classes]
        return logits