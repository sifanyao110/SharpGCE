import torch
import torch.nn as nn
import torch.nn.functional as F


class MPSsafeModule(nn.Module):
    """确保所有操作MPS安全的基类"""

    def __init__(self):
        super().__init__()
        self._mps_initialized = False

    def _ensure_4d(self, x):
        """确保输入是4D张量 (N,C,H,W)"""
        if x.dim() == 2:
            return x.unsqueeze(-1).unsqueeze(-1)  # (N,C) -> (N,C,1,1)
        elif x.dim() == 3:
            return x.unsqueeze(1)  # (N,H,W) -> (N,1,H,W)
        return x

    def _safe_contiguous(self, x):
        """安全的连续化处理"""
        if x.device.type == 'mps':
            x = self._ensure_4d(x)
            if x.is_contiguous(memory_format=torch.channels_last):
                return x
            return x.contiguous().to(memory_format=torch.contiguous_format)
        return x.contiguous()


class ResidualBlock(MPSsafeModule):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.norm1 = nn.InstanceNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.norm2 = nn.InstanceNorm2d(out_c)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.InstanceNorm2d(out_c)
            )

    def forward(self, x):
        x = self._safe_contiguous(x)
        out = F.leaky_relu(self.norm1(self.conv1(x)), 0.2)
        out = self.norm2(self.conv2(out))
        return F.leaky_relu(out + self.shortcut(x), 0.2)


class SharpGCE(MPSsafeModule):
    def __init__(self, in_c=1, base_dim=64):
        super().__init__()
        # 下采样
        self.enc1 = ResidualBlock(in_c, base_dim, 2)
        self.enc2 = ResidualBlock(base_dim, base_dim * 2, 2)
        self.enc3 = ResidualBlock(base_dim * 2, base_dim * 4, 2)

        # 时序模块
        self.temporal = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_dim * 4, 64),
            nn.LayerNorm(64),
            nn.LeakyReLU(0.2)
        )

        # 上采样
        self.up1 = self._upsample_block(base_dim * 4 + 64, base_dim * 2)
        self.up2 = self._upsample_block(base_dim * 2 + base_dim * 2, base_dim)
        self.up3 = self._upsample_block(base_dim + base_dim, base_dim // 2)

        self.final = nn.Sequential(
            nn.Conv2d(base_dim // 2, base_dim // 4, 3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(base_dim // 4, 1, 3, padding=1),
            nn.Sigmoid()
        )

    def _upsample_block(self, in_c, out_c):
        return nn.Sequential(
            nn.PixelShuffle(2),
            nn.Conv2d(in_c // 4, out_c, 3, padding=1),
            nn.InstanceNorm2d(out_c),
            nn.LeakyReLU(0.2)
        )

    def _safe_expand(self, delta, spatial_size):
        """完全安全的维度扩展"""
        B, C = delta.shape
        H, W = spatial_size
        if delta.device.type == 'mps':
            # MPS设备专用实现
            result = torch.zeros(B, C, H, W, device=delta.device)
            delta = delta.view(B, C, 1, 1)
            return result.copy_(delta.expand(-1, -1, H, W))
        else:
            # 其他设备的标准实现
            return delta.view(B, C, 1, 1).expand(-1, -1, H, W)

    def forward(self, early, late):
        # 输入处理
        early = self._safe_contiguous(early)
        late = self._safe_contiguous(late)

        # 编码
        e1 = self.enc1(early)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        # 时序特征
        late_feat = self.enc3(self.enc2(self.enc1(late)))
        delta = self.temporal(late_feat) - self.temporal(e3)

        # 安全维度调整
        temp = self._safe_expand(delta, e3.shape[-2:])

        # 解码
        d1 = self.up1(self._safe_contiguous(torch.cat([e3, temp], dim=1)))
        d2 = self.up2(self._safe_contiguous(torch.cat([d1, e2], dim=1)))
        d3 = self.up3(self._safe_contiguous(torch.cat([d2, e1], dim=1)))

        return self.final(d3)