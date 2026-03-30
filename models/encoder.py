import torch
import torch.nn as nn
from models.fusion import BiAttnModule

class Conv2dBR(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x): return self.relu(self.bn(self.conv(x)))

class DualStreamEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb_stream = nn.Sequential(Conv2dBR(3, 8, 2), Conv2dBR(8, 16, 2))
        self.geo_stream = nn.Sequential(Conv2dBR(1, 8, 2), Conv2dBR(8, 16, 2))
        self.fusion = BiAttnModule(channels=16) 
        self.out_conv = nn.Conv2d(16, 32, kernel_size=1)

    def forward(self, img, prior):
        if prior.dim() == 3: prior = prior.unsqueeze(1)
        return self.out_conv(self.fusion(self.rgb_stream(img), self.geo_stream(prior)))