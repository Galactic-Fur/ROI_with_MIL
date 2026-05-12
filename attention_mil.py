import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionMIL(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=256):
        super(AttentionMIL, self).__init__()

        # Attention network
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

        # Classifier (dummy for now)
        self.classifier = nn.Linear(input_dim, 1)

    def forward(self, x):
        """
        x: (N, 2048)
        """

        # -----------------------
        # Attention scores
        # -----------------------
        raw_A = self.attention(x)        # (N, 1)
        A = torch.softmax(raw_A, dim=0)  # normalize across patches

        # -----------------------
        # Weighted aggregation
        # -----------------------
        M = torch.sum(A * x, dim=0)  # (2048)

        # -----------------------
        # Classification
        # -----------------------
        out = self.classifier(M)     # (1)

        return out, A, raw_A