import torch
import torch.nn as nn
import torch.nn.functional as F


class SharpnessLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)

    def forward(self, real, fake):
        # 将滤波器移到相同设备
        self.sobel_x = self.sobel_x.to(real.device)
        self.sobel_y = self.sobel_y.to(real.device)

        # 计算边缘
        real_grad_x = F.conv2d(real, self.sobel_x, padding=1)
        real_grad_y = F.conv2d(real, self.sobel_y, padding=1)
        real_edge = torch.sqrt(real_grad_x ** 2 + real_grad_y ** 2)

        fake_grad_x = F.conv2d(fake, self.sobel_x, padding=1)
        fake_grad_y = F.conv2d(fake, self.sobel_y, padding=1)
        fake_edge = torch.sqrt(fake_grad_x ** 2 + fake_grad_y ** 2)

        return F.l1_loss(fake_edge, real_edge)


class GANLoss(nn.Module):
    def __init__(self, adv_weight=0.1, recon_weight=1.0, edge_weight=0.3):
        super().__init__()
        self.adv_weight = adv_weight
        self.recon_weight = recon_weight
        self.edge_weight = edge_weight
        self.edge_loss = SharpnessLoss()

    def forward(self, real, fake, d_real=None, d_fake=None):
        losses = {}

        # 重建损失 (L1 + SSIM)
        losses['recon'] = F.l1_loss(fake, real)

        # 对抗损失
        if d_fake is not None:
            losses['adv'] = F.binary_cross_entropy_with_logits(
                d_fake, torch.ones_like(d_fake))

        # 边缘清晰度损失
        losses['edge'] = self.edge_loss(real, fake)

        # 总损失
        total_loss = losses['recon'] * self.recon_weight
        if 'adv' in losses:
            total_loss += losses['adv'] * self.adv_weight
        total_loss += losses['edge'] * self.edge_weight

        return total_loss, losses