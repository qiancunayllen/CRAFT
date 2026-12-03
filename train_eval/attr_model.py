import clip
import torch
import torch.nn as nn


class AttrViT(nn.Module):
    def __init__(self, n_attr, device="cuda"):
        super().__init__()
        model, _ = clip.load("ViT-B/16", device=device)
        self.visual = model.visual.float()
        self.embed_dim = self.visual.proj.shape[1]  # 512
        self.cbl = nn.Linear(self.embed_dim, n_attr)

        # Freeze the whole backbone, then unfreeze the last transformer block + ln_post + proj
        for p in self.visual.parameters():
            p.requires_grad = False
        for blk in self.visual.transformer.resblocks[-1:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.visual.ln_post.parameters():
            p.requires_grad = True
        self.visual.proj.requires_grad = True

    def forward(self, x):
        feat = self.visual(x)          # [B, 512]
        logit = self.cbl(feat)         # logit [B, N]
        return logit
