import os
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from models.generator import SharpGCE
from models.discriminator import Discriminator
from utils.data_loader import get_loaders
from utils.losses import GANLoss
from tqdm import tqdm


class Trainer:
    def __init__(self, config):
        # 1. 初始化设备（必须首先执行）
        self.device = self._get_device()
        print(f"Using device: {self.device}")

        # 2. 验证配置
        self.config = self._validate_config(config)

        # 3. 初始化模型（区分MPS和其他设备）
        self._init_models()

        # 4. MPS设备特殊处理
        if str(self.device) == 'mps':
            self._mps_warmup()

        # 5. 初始化优化器
        self._init_optimizers()

        # 6. 加载数据
        self._init_dataloaders()

        # 7. 创建目录
        os.makedirs(self.config['paths']['model_dir'], exist_ok=True)
        os.makedirs(self.config['paths']['log_dir'], exist_ok=True)
        os.makedirs(self.config['paths']['vis_dir'], exist_ok=True)

        # 8. 初始化训练状态
        self.best_ssim = 0
        self.current_epoch = 0
        self.writer = SummaryWriter(self.config['paths']['log_dir'])

    def _get_device(self):
        """自动选择可用设备"""
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _validate_config(self, config):
        """验证并标准化配置"""
        required_keys = ['data_root', 'img_size', 'batch_size',
                         'epochs', 'base_dim', 'training', 'paths']
        for key in required_keys:
            if key not in config:
                raise ValueError(f"Missing required config key: {key}")

        return {
            'data_root': str(config['data_root']),
            'img_size': tuple(map(int, config['img_size'])),
            'batch_size': int(config['batch_size']),
            'epochs': int(config['epochs']),
            'base_dim': int(config['base_dim']),
            'training': {
                'lr': float(config['training']['lr']),
                'betas': tuple(map(float, config['training']['betas'])),
                'weight_decay': float(config['training']['weight_decay']),
                'adv_weight': float(config['training']['adv_weight']),
                'recon_weight': float(config['training']['recon_weight']),
                'edge_weight': float(config['training']['edge_weight'])
            },
            'paths': {
                'model_dir': str(config['paths']['model_dir']),
                'log_dir': str(config['paths']['log_dir']),
                'vis_dir': str(config['paths']['vis_dir'])
            }
        }

    def _init_models(self):
        """初始化生成器和判别器"""
        self.G = SharpGCE(base_dim=self.config['base_dim']).to(self.device)
        self.D = Discriminator().to(self.device)

    def _mps_warmup(self):
        """MPS设备预热和优化"""
        torch.mps.set_per_process_memory_fraction(0.8)
        dummy = torch.rand(2, 1, 256, 256, device=self.device)
        _ = self.G(dummy, dummy)
        _ = self.D(dummy)
        torch.mps.empty_cache()

    def _init_optimizers(self):
        """初始化优化器和损失函数"""
        self.opt_g = torch.optim.AdamW(
            self.G.parameters(),
            lr=self.config['training']['lr'],
            betas=self.config['training']['betas'],
            weight_decay=self.config['training']['weight_decay']
        )
        self.opt_d = torch.optim.AdamW(
            self.D.parameters(),
            lr=self.config['training']['lr'] * 0.5,
            betas=self.config['training']['betas']
        )
        self.criterion = GANLoss(
            adv_weight=self.config['training']['adv_weight'],
            recon_weight=self.config['training']['recon_weight'],
            edge_weight=self.config['training']['edge_weight']
        )

    def _init_dataloaders(self):
        """初始化数据加载器"""
        try:
            self.train_loader, self.val_loader = get_loaders(self.config)
            print(f"Training samples: {len(self.train_loader.dataset)}, "
                  f"Validation samples: {len(self.val_loader.dataset)}")
        except Exception as e:
            raise RuntimeError(f"Data loading failed: {str(e)}")

    def train_epoch(self, epoch):
        """训练单个epoch"""
        self.G.train()
        self.D.train()

        train_bar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch in train_bar:
            # 数据准备（确保内存连续）
            early = batch['early'].to(self.device).contiguous()
            late = batch['late'].to(self.device).contiguous()

            # 判别器更新
            self.opt_d.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake = self.G(early, late)

            real_pred = self.D(late)
            fake_pred = self.D(fake.detach())
            loss_d = (F.binary_cross_entropy_with_logits(real_pred, torch.ones_like(real_pred)) +
                      F.binary_cross_entropy_with_logits(fake_pred, torch.zeros_like(fake_pred))) * 0.5
            loss_d.backward()
            self.opt_d.step()

            # 生成器更新
            self.opt_g.zero_grad(set_to_none=True)
            fake = self.G(early, late)
            loss_g, loss_dict = self.criterion(late, fake, d_fake=self.D(fake))
            loss_g.backward()
            self.opt_g.step()

            # 更新进度条
            train_bar.set_postfix({
                'D_loss': loss_d.item(),
                'G_loss': loss_g.item(),
                'Recon': loss_dict['recon'].item()
            })

            # MPS设备内存清理
            if str(self.device) == 'mps':
                torch.mps.empty_cache()

    def validate(self):
        """验证集评估"""
        self.G.eval()
        total_ssim = 0.0
        # 确保可视化目录存在
        os.makedirs(self.config['paths']['vis_dir'], exist_ok=True)
        with torch.no_grad():
            for i,batch in enumerate(tqdm(self.val_loader, desc='Validating')):
                early = batch['early'].to(self.device)
                late = batch['late'].to(self.device)
                fake = self.G(early, late)
                # 每个epoch只保存第一个batch的结果（避免生成太多文件）
                if i == 0:
                    save_path = os.path.join(
                        self.config['paths']['vis_dir'],
                        f"compare_epoch{self.current_epoch}.png"
                    )
                    try:
                        from utils.visualize import Visualizer
                        Visualizer.save_comparison(early, late, fake, save_path)
                        print(f"\n可视化结果已保存至: {save_path}")
                    except Exception as e:
                        print(f"\n可视化保存失败: {str(e)}")

                total_ssim += self._calculate_ssim(late, fake).item()
        return total_ssim / len(self.val_loader)

    def _calculate_ssim(self, real, fake):
        """简化SSIM计算"""
        C1, C2 = (0.01 * 1) ** 2, (0.03 * 1) ** 2
        mu_x, mu_y = real.mean(), fake.mean()
        sigma_x, sigma_y = real.std(), fake.std()
        sigma_xy = ((real - mu_x) * (fake - mu_y)).mean()
        return ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
            ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x ** 2 + sigma_y ** 2 + C2))

    def run(self):
        """主训练循环"""
        try:
            for epoch in range(self.current_epoch, self.config['epochs']):
                self.current_epoch = epoch
                self.train_epoch(epoch)

                # 定期验证和保存
                if epoch % 5 == 0:
                    val_ssim = self.validate()
                    self.writer.add_scalar('Metrics/SSIM', val_ssim, epoch)

                    if val_ssim > self.best_ssim:
                        self.best_ssim = val_ssim
                        torch.save(
                            self.G.state_dict(),
                            os.path.join(self.config['paths']['model_dir'], 'best_G.pth')
                        )

                    print(f"Epoch {epoch:03d} | SSIM: {val_ssim:.4f} (Best: {self.best_ssim:.4f})")

        except KeyboardInterrupt:
            print("\nTraining interrupted. Saving checkpoint...")
            torch.save({
                'epoch': self.current_epoch,
                'G_state': self.G.state_dict(),
                'D_state': self.D.state_dict(),
                'best_ssim': self.best_ssim
            }, os.path.join(self.config['paths']['model_dir'], 'interrupt_checkpoint.pth'))
        finally:
            self.writer.close()


def load_config(config_path):
    """安全加载配置文件"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)
        if not config:
            raise ValueError("Config file is empty")
        return config


if __name__ == "__main__":
    try:
        config = load_config("configs/train_config.yaml")
        trainer = Trainer(config)
        trainer.run()
    except Exception as e:
        print(f"Fatal error: {str(e)}")
        exit(1)