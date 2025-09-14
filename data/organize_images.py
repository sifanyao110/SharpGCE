import os
import shutil
from sklearn.model_selection import train_test_split


def organize_images(input_dir, output_dir="data", test_size=0.2, random_state=42):
    """
    将图像按early/late分类，并使用统一编号实现对应
    :param input_dir: 包含所有JPEG图像的输入目录
    :param output_dir: 输出目录（默认生成data文件夹）
    :param test_size: 测试集比例
    :param random_state: 随机种子
    """
    # 创建输出目录结构
    train_early_dir = os.path.join(output_dir, "train", "early")
    train_late_dir = os.path.join(output_dir, "train", "late")
    test_early_dir = os.path.join(output_dir, "test", "early")
    test_late_dir = os.path.join(output_dir, "test", "late")

    os.makedirs(train_early_dir, exist_ok=True)
    os.makedirs(train_late_dir, exist_ok=True)
    os.makedirs(test_early_dir, exist_ok=True)
    os.makedirs(test_late_dir, exist_ok=True)

    # 获取所有JPG图像并排序
    all_images = sorted([f for f in os.listdir(input_dir) if f.lower().endswith('.jpg')])

    # 检查图像数量是否为偶数
    if len(all_images) % 2 != 0:
        raise ValueError("图像数量必须是偶数（每个患者需2张图像）")

    # 按顺序两两配对 [(img1, img2), (img3, img4), ...]
    image_pairs = [(all_images[i], all_images[i + 1]) for i in range(0, len(all_images), 2)]

    # 按患者对划分训练集和测试集
    train_pairs, test_pairs = train_test_split(image_pairs, test_size=test_size, random_state=random_state)

    # 复制文件到对应目录（添加统一编号）
    def copy_files(pairs, early_dir, late_dir, start_idx=1):
        for idx, (img1, img2) in enumerate(pairs, start=start_idx):
            # 新文件名格式：early_1.jpg / late_1.jpg
            shutil.copy2(os.path.join(input_dir, img1), os.path.join(early_dir, f"early_{idx}.jpg"))
            shutil.copy2(os.path.join(input_dir, img2), os.path.join(late_dir, f"late_{idx}.jpg"))

    # 处理训练集和测试集
    copy_files(train_pairs, train_early_dir, train_late_dir, start_idx=1)
    copy_files(test_pairs, test_early_dir, test_late_dir, start_idx=len(train_pairs) + 1)

    print(f"组织完成！\n训练集患者数: {len(train_pairs)}\n测试集患者数: {len(test_pairs)}")
    print(
        f"输出目录结构:\n{output_dir}/\n  ├── train/\n  │   ├── early/\n  │   │   ├── early_1.jpg\n  │   │   └── ...\n  │   └── late/\n  │       ├── late_1.jpg\n  │       └── ...\n  └── test/\n      ├── early/\n      │   ├── early_{len(train_pairs) + 1}.jpg\n      │   └── ...\n      └── late/\n          ├── late_{len(train_pairs) + 1}.jpg\n          └── ...")


if __name__ == "__main__":
    # 使用示例（修改为你的实际路径）
    input_directory = "/Users/yaosifan/Desktop/ceshi/1-2906"  # 替换为包含所有JPG图像的目录
    organize_images(input_directory)