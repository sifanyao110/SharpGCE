import matplotlib

matplotlib.use('Agg')  # 非交互式后台模式，必须放在plt导入前
import matplotlib.pyplot as plt
import torchvision.utils as vutils
import torch
import os


class Visualizer:
    @staticmethod
    def save_comparison(early, real, fake, save_path):
        """增强版保存函数，包含错误处理"""
        try:
            # 自动创建目录
            os.makedirs(os.path.dirname(save_path), exist_ok=True)

            """保存清晰对比图"""
            early = early.cpu()[:4]
            real = real.cpu()[:4]
            fake = fake.cpu()[:4]

            # 计算差异图（添加极小值防止除零）
            diff = (fake - real).abs()
            diff = diff / (diff.max() + 1e-6)  # 安全归一化

            grid = vutils.make_grid(
                torch.cat([early, real, fake, diff]),
                nrow=4,
                padding=10,
                normalize=True,
                scale_each=True
            )
            # 保存图像
            vutils.save_image(grid, save_path)
            return True
        except Exception as e:
            print(f"[Visualizer Error] 保存失败: {str(e)}")
            return False

    @staticmethod
    def plot_metrics(metrics, save_path=None):
        """绘制训练指标"""
        try:
            plt.figure(figsize=(12, 4))

            plt.subplot(131)
            plt.plot(metrics.get('ssim', []), label='SSIM')
            plt.title('Image Quality')
            plt.legend()

            plt.subplot(132)
            plt.plot(metrics.get('edge_loss', []), label='Edge Loss')
            plt.title('Sharpness')
            plt.legend()

            plt.subplot(133)
            plt.plot(metrics.get('adv_loss', []), label='Adv Loss')
            plt.title('Adversarial')
            plt.legend()

            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.savefig(save_path, bbox_inches='tight', dpi=300)
                plt.close()
            else:
                plt.show()
        except Exception as e:
            print(f"[Visualizer Error] 绘制指标失败: {str(e)}")