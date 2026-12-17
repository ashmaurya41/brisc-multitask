import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))

    def forward(self, x):
        return self.b(x)


class MultiTaskNet(nn.Module):
    """Swin-Tiny shared encoder + U-Net-style decoder (mask) + pooled multi-scale head (4 classes)."""

    def __init__(self, pretrained=False, p_dec=0.1, p_cls=0.3):
        super().__init__()
        self.enc = timm.create_model("swin_tiny_patch4_window7_224", pretrained=pretrained,
                                     features_only=True, out_indices=(0, 1, 2, 3))
        self.ch = self.enc.feature_info.channels()
        c = self.ch
        self.d3 = ConvBlock(c[3] + c[2], 256)
        self.d2 = ConvBlock(256 + c[1], 128)
        self.d1 = ConvBlock(128 + c[0], 64)
        self.head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32),
                                  nn.ReLU(True), nn.Conv2d(32, 1, 1))
        self.drop = nn.Dropout2d(p_dec)
        tot = sum(c)
        self.cls = nn.Sequential(nn.LayerNorm(tot), nn.Dropout(p_cls), nn.Linear(tot, 256),
                                 nn.GELU(), nn.Dropout(p_cls), nn.Linear(256, 4))
        self.log_vars = nn.Parameter(torch.zeros(2))

    def encode(self, x):
        fs = self.enc(x)
        return [f.permute(0, 3, 1, 2).contiguous() if f.shape[-1] == c else f for f, c in zip(fs, self.ch)]

    def forward(self, x):
        H, W = x.shape[-2:]
        f0, f1, f2, f3 = self.encode(x)
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear",
                                                   align_corners=False), b], 1)
        d = self.drop(self.d3(up(f3, f2)))
        d = self.drop(self.d2(up(d, f1)))
        d = self.drop(self.d1(up(d, f0)))
        seg = F.interpolate(self.head(d), size=(H, W), mode="bilinear", align_corners=False)
        pooled = torch.cat([f.mean((2, 3)) for f in (f0, f1, f2, f3)], 1)
        return seg, self.cls(pooled)
