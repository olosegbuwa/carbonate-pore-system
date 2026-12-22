import torch
from torch import nn

class BottleneckPoreViT(nn.Module):
    def __init__(self, stream_dims, bottleneck_dim=16, dropout=0.50, spatial_mask_p=0.20, n_classes=5):
        super().__init__()
        self.stream_names = list(stream_dims.keys())
        self.spatial_mask_p = spatial_mask_p
        self.encoders = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(dim, bottleneck_dim),
                nn.LayerNorm(bottleneck_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            for name, dim in stream_dims.items()
        })
        total_b = bottleneck_dim * len(self.stream_names)
        self.gate = nn.Sequential(nn.Linear(total_b, len(self.stream_names)), nn.Softmax(dim=-1))
        self.head = nn.Sequential(
            nn.Linear(total_b, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, n_classes),
        )

    def forward(self, inputs_dict):
        proj = []
        for name in self.stream_names:
            z = self.encoders[name](inputs_dict[name])
            if self.training and name == "spa" and self.spatial_mask_p > 0:
                keep = (torch.rand(z.size(0), 1, device=z.device) >= self.spatial_mask_p).float()
                z = z * keep / (1.0 - self.spatial_mask_p)
            proj.append(z)
        cat = torch.cat(proj, dim=-1)
        if len(self.stream_names) > 1:
            w = self.gate(cat)  # (B, K)
            gated = torch.cat([proj[k] * w[:, k:k+1] * len(self.stream_names) for k in range(len(self.stream_names))], dim=-1)
        else:
            gated = cat
        return self.head(gated)

