import torch.nn as nn


class Discriminator(nn.Module):
    def __init__(self, in_c=1):
        super().__init__()
        self.model = nn.Sequential(
            # 输入: [B,1,256,256]
            nn.Conv2d(in_c, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2),

            nn.Conv2d(256, 1, 4, 1, 1)
        )

    def forward(self, x):
        return self.model(x)