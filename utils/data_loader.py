import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler


class TubalDataset(Dataset):
    def __init__(self, data_root, phase='train', img_size=(256, 256)):
        self.img_size = tuple(img_size)
        self.phase = phase
        self.early_dir = os.path.join(data_root, phase, 'early')
        self.late_dir = os.path.join(data_root, phase, 'late')

        # 验证目录存在
        if not os.path.exists(self.early_dir):
            raise FileNotFoundError(f"Early phase directory not found: {self.early_dir}")
        if not os.path.exists(self.late_dir):
            raise FileNotFoundError(f"Late phase directory not found: {self.late_dir}")

        # 自动匹配成对文件
        self.pairs = self._match_pairs()
        if len(self.pairs) == 0:
            raise ValueError(f"No valid image pairs found in {self.early_dir}")

    def _match_pairs(self):
        """匹配early/late图像对"""
        early_files = {f.split('_')[1].split('.')[0]: f for f in os.listdir(self.early_dir)
                       if f.startswith('early_') and (f.endswith('.jpg') or f.endswith('.png'))}
        late_files = {f.split('_')[1].split('.')[0]: f for f in os.listdir(self.late_dir)
                      if f.startswith('late_') and (f.endswith('.jpg') or f.endswith('.png'))}

        common_ids = set(early_files) & set(late_files)
        return [(early_files[id_], late_files[id_]) for id_ in sorted(common_ids)]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        early_path = os.path.join(self.early_dir, self.pairs[idx][0])
        late_path = os.path.join(self.late_dir, self.pairs[idx][1])

        try:
            # 使用OpenCV加速加载
            early = cv2.imread(early_path, cv2.IMREAD_GRAYSCALE)
            late = cv2.imread(late_path, cv2.IMREAD_GRAYSCALE)

            if early is None or late is None:
                raise ValueError(f"Failed to load image pair: {early_path} or {late_path}")

            # 高质量resize
            early = cv2.resize(early, self.img_size[::-1], interpolation=cv2.INTER_LANCZOS4)
            late = cv2.resize(late, self.img_size[::-1], interpolation=cv2.INTER_LANCZOS4)

            # 转为Tensor并归一化
            early = torch.from_numpy(early).float().unsqueeze(0) / 255.0
            late = torch.from_numpy(late).float().unsqueeze(0) / 255.0

            return {
                'early': early.contiguous(),
                'late': late.contiguous(),
                'patient_id': self.pairs[idx][0].split('_')[1].split('.')[0]
            }

        except Exception as e:
            print(f"Error loading {early_path}: {str(e)}")
            return self.__getitem__((idx + 1) % len(self.pairs))  # 自动跳过损坏文件


def get_loaders(config, distributed=False):
    """
    获取训练和验证数据加载器
    :param config: 配置字典
    :param distributed: 是否分布式训练
    :return: (train_loader, val_loader)
    """
    train_set = TubalDataset(config['data_root'], 'train', config['img_size'])
    val_set = TubalDataset(config['data_root'], 'test', config['img_size'])

    # 通用加载参数
    common_args = {
        'batch_size': config['batch_size'],
        'num_workers': min(4, os.cpu_count()),
        'pin_memory': True,
        'persistent_workers': True,
        'generator': torch.Generator(device='cpu')
    }

    if distributed:
        train_sampler = DistributedSampler(train_set)
        val_sampler = DistributedSampler(val_set, shuffle=False)

        train_loader = DataLoader(
            train_set,
            sampler=train_sampler,
            drop_last=True,
            **common_args
        )
        val_loader = DataLoader(
            val_set,
            sampler=val_sampler,
            drop_last=False,
            **common_args
        )
    else:
        train_loader = DataLoader(
            train_set,
            shuffle=True,
            drop_last=True,
            **common_args
        )
        val_loader = DataLoader(
            val_set,
            shuffle=False,
            drop_last=False,
            **common_args
        )

    return train_loader, val_loader