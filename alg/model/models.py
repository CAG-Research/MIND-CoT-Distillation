"""Meta-gating network over question and per-perspective CoT embeddings."""

import torch
import torch.nn as nn


class MetaGatingNetwork(nn.Module):
    """Scores K perspectives from concatenated Q/CoT embeddings with synergy attention."""

    def __init__(self, hidden_dim, num_perspectives, initial_bias=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.K = num_perspectives

        self.align_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.synergy_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)

        self.scoring_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(num_perspectives)
            ]
        )

        self.perspective_bias = nn.Parameter(torch.zeros(num_perspectives))
        if initial_bias:
            with torch.no_grad():
                self.perspective_bias.copy_(torch.tensor(initial_bias))

    def forward(self, q_emb, cot_embs):
        """Returns logits [B, K] given q_emb [B, H] and cot_embs [B, K, H]."""
        B, K, H = cot_embs.size()
        q_exp = q_emb.unsqueeze(1).expand(-1, K, -1)
        raw_feat = torch.cat([q_exp, cot_embs], dim=-1)
        e_k = self.align_mlp(raw_feat)

        attn_output, _ = self.synergy_attn(e_k, e_k, e_k)
        z_k = self.norm(e_k + attn_output)

        scores = []
        for k in range(self.K):
            feat_k = z_k[:, k, :]
            s_k = self.scoring_heads[k](feat_k)
            scores.append(s_k)

        logits = torch.cat(scores, dim=1)
        logits = logits + self.perspective_bias
        return logits
