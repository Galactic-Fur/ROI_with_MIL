import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionMIL(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=256):
        super(AttentionMIL, self).__init__()

        # Attention network
        self.attention_V = nn.Linear(input_dim, hidden_dim)
        self.attention_U = nn.Linear(input_dim, hidden_dim)
        self.attention_w = nn.Linear(hidden_dim, 1)

        # Classifier (dummy for now)
        self.classifier = nn.Linear(input_dim, 3)
        self.instance_classifier = nn.Linear(input_dim, 3)

    def forward(self, x):
        """
        x: (N, 2048)
        """
        
        # -----------------------
        # Attention scores
        # -----------------------
        A_V = torch.tanh(self.attention_V(x)) # (N, hidden)
        A_U = torch.sigmoid(self.attention_U(x)) # (N, hidden)

        A = A_V * A_U # element-wise

        raw_A = self.attention_w(A) # (N,1)
        A = torch.softmax(raw_A, dim=0)
        
        k = max(1, int(0.1 * x.size(0)))  # top 10%

        # Top-K (important patches)
        topk_values, topk_indices = torch.topk(A.squeeze(), k)

        # Bottom-K (least important patches)
        bottomk_values, bottomk_indices = torch.topk(-A.squeeze(), k)

        topk_feats = x[topk_indices].view(-1, x.size(1))
        bottomk_feats = x[bottomk_indices].view(-1, x.size(1))

        # Instance predictions
        topk_logits = self.instance_classifier(topk_feats)       # (k, 3)
        bottomk_logits = self.instance_classifier(bottomk_feats) # (k, 3)

        # -----------------------
        # Weighted aggregation
        # -----------------------
        M = torch.sum(A * x, dim=0)  # (2048)

        # -----------------------
        # Classification
        # -----------------------
        out = self.classifier(M)     # (1)

        return out, A, raw_A, topk_logits, bottomk_logits