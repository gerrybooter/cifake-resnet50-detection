"""
数据探索与可视化脚本
生成课程报告第一章所需的所有图表
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from PIL import Image
from collections import Counter
import seaborn as sns
import random

# ============ 配置 ============
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")


def count_images(directory):
    """统计目录下的图片数量"""
    count = 0
    for f in os.listdir(directory):
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            count += 1
    return count


def load_random_images(directory, n=10, seed=42):
    """从目录中随机加载n张图片"""
    random.seed(seed)
    files = [f for f in os.listdir(directory) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    selected = random.sample(files, min(n, len(files)))
    images = []
    for f in selected:
        img = Image.open(os.path.join(directory, f)).convert('RGB')
        images.append(np.array(img))
    return images


def load_all_images_as_array(directory, max_count=5000, seed=42):
    """加载图片为numpy数组（用于统计分析，限制数量以节省内存）"""
    random.seed(seed)
    files = [f for f in os.listdir(directory) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    if len(files) > max_count:
        files = random.sample(files, max_count)
    images = []
    for f in files:
        img = Image.open(os.path.join(directory, f)).convert('RGB')
        images.append(np.array(img))
    return np.array(images)


def plot_sample_images():
    """图1：展示REAL和FAKE样本图片对比"""
    print("[1/6] 生成样本图片对比图...")
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.5))

    real_images = load_random_images(os.path.join(TRAIN_DIR, "REAL"), n=8)
    fake_images = load_random_images(os.path.join(TRAIN_DIR, "FAKE"), n=8)

    for i, img in enumerate(real_images):
        axes[0, i].imshow(img)
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_ylabel("真实图片\n(REAL)", fontsize=12, fontweight='bold', rotation=0, labelpad=60)

    for i, img in enumerate(fake_images):
        axes[1, i].imshow(img)
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_ylabel("AI生成\n(FAKE)", fontsize=12, fontweight='bold', rotation=0, labelpad=60)

    fig.suptitle("真实图片 vs AI生成图片 样本对比", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_sample_images.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("    [OK] 已保存 01_sample_images.png")


def plot_dataset_statistics():
    """图2：数据集统计柱状图"""
    print("[2/6] 生成数据集统计图...")

    train_real = count_images(os.path.join(TRAIN_DIR, "REAL"))
    train_fake = count_images(os.path.join(TRAIN_DIR, "FAKE"))
    test_real = count_images(os.path.join(TEST_DIR, "REAL"))
    test_fake = count_images(os.path.join(TEST_DIR, "FAKE"))

    print(f"    训练集: REAL={train_real}, FAKE={train_fake}")
    print(f"    测试集: REAL={test_real}, FAKE={test_fake}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 左图：训练集 vs 测试集
    categories = ['训练集', '测试集']
    real_counts = [train_real, test_real]
    fake_counts = [train_fake, test_fake]
    x = np.arange(len(categories))
    width = 0.3

    bars1 = axes[0].bar(x - width/2, real_counts, width, label='真实图片 (REAL)',
                         color='#2ecc71', edgecolor='white', linewidth=1.5)
    bars2 = axes[0].bar(x + width/2, fake_counts, width, label='AI生成图片 (FAKE)',
                         color='#e74c3c', edgecolor='white', linewidth=1.5)

    axes[0].set_ylabel('图片数量', fontsize=12)
    axes[0].set_title('数据集划分统计', fontsize=13, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(categories, fontsize=11)
    axes[0].legend(fontsize=10)
    axes[0].bar_label(bars1, padding=3, fontsize=10)
    axes[0].bar_label(bars2, padding=3, fontsize=10)

    # 右图：饼图 - 总体比例
    total_real = train_real + test_real
    total_fake = train_fake + test_fake
    sizes = [total_real, total_fake]
    labels = [f'真实图片\n({total_real}张)', f'AI生成图片\n({total_fake}张)']
    colors = ['#2ecc71', '#e74c3c']
    explode = (0.05, 0.05)

    axes[1].pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
                shadow=True, startangle=90, textprops={'fontsize': 11})
    axes[1].set_title('数据集类别比例', fontsize=13, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_dataset_statistics.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("    [OK] 已保存 02_dataset_statistics.png")

    return {
        'train_real': train_real, 'train_fake': train_fake,
        'test_real': test_real, 'test_fake': test_fake
    }


def plot_rgb_histogram():
    """图3：RGB三通道直方图对比"""
    print("[3/6] 生成RGB直方图对比（加载图片中，请稍候）...")

    real_images = load_all_images_as_array(os.path.join(TRAIN_DIR, "REAL"), max_count=3000)
    fake_images = load_all_images_as_array(os.path.join(TRAIN_DIR, "FAKE"), max_count=3000)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    channel_names = ['Red', 'Green', 'Blue']
    channel_colors = ['#e74c3c', '#2ecc71', '#3498db']

    for i, (name, color) in enumerate(zip(channel_names, channel_colors)):
        real_channel = real_images[:, :, :, i].flatten()
        fake_channel = fake_images[:, :, :, i].flatten()

        axes[i].hist(real_channel, bins=64, alpha=0.6, color=color, label='REAL',
                     density=True, edgecolor='none')
        axes[i].hist(fake_channel, bins=64, alpha=0.4, color='gray', label='FAKE',
                     density=True, edgecolor='none', linestyle='--')
        axes[i].set_title(f'{name} 通道分布', fontsize=12, fontweight='bold')
        axes[i].set_xlabel('像素值', fontsize=10)
        axes[i].set_ylabel('密度', fontsize=10)
        axes[i].legend(fontsize=10)

    fig.suptitle("真实图片 vs AI生成图片 — RGB 通道直方图对比", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_rgb_histogram.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("    [OK] 已保存 03_rgb_histogram.png")


def plot_pixel_mean_std():
    """图4：像素均值和标准差对比"""
    print("[4/6] 生成像素均值/标准差对比图...")

    real_images = load_all_images_as_array(os.path.join(TRAIN_DIR, "REAL"), max_count=3000)
    fake_images = load_all_images_as_array(os.path.join(TRAIN_DIR, "FAKE"), max_count=3000)

    # 计算每张图片的均值和标准差
    real_means = real_images.mean(axis=(1, 2, 3))
    fake_means = fake_images.mean(axis=(1, 2, 3))
    real_stds = real_images.std(axis=(1, 2, 3))
    fake_stds = fake_images.std(axis=(1, 2, 3))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 均值分布
    axes[0].hist(real_means, bins=50, alpha=0.7, color='#2ecc71', label='REAL', density=True)
    axes[0].hist(fake_means, bins=50, alpha=0.7, color='#e74c3c', label='FAKE', density=True)
    axes[0].set_title('像素均值分布', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('像素均值', fontsize=11)
    axes[0].set_ylabel('密度', fontsize=11)
    axes[0].legend(fontsize=11)
    axes[0].axvline(real_means.mean(), color='#27ae60', linestyle='--', linewidth=1.5,
                    label=f'REAL均值: {real_means.mean():.1f}')
    axes[0].axvline(fake_means.mean(), color='#c0392b', linestyle='--', linewidth=1.5,
                    label=f'FAKE均值: {fake_means.mean():.1f}')
    axes[0].legend(fontsize=9)

    # 标准差分布
    axes[1].hist(real_stds, bins=50, alpha=0.7, color='#2ecc71', label='REAL', density=True)
    axes[1].hist(fake_stds, bins=50, alpha=0.7, color='#e74c3c', label='FAKE', density=True)
    axes[1].set_title('像素标准差分布', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('像素标准差', fontsize=11)
    axes[1].set_ylabel('密度', fontsize=11)
    axes[1].legend(fontsize=11)
    axes[1].axvline(real_stds.mean(), color='#27ae60', linestyle='--', linewidth=1.5,
                    label=f'REAL均值: {real_stds.mean():.1f}')
    axes[1].axvline(fake_stds.mean(), color='#c0392b', linestyle='--', linewidth=1.5,
                    label=f'FAKE均值: {fake_stds.mean():.1f}')
    axes[1].legend(fontsize=9)

    fig.suptitle("真实图片 vs AI生成图片 — 像素统计特征对比", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_pixel_statistics.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("    [OK] 已保存 04_pixel_statistics.png")


def plot_image_size_info():
    """图5：展示图片尺寸信息"""
    print("[5/6] 生成图片尺寸信息...")

    sample_img = Image.open(os.path.join(TRAIN_DIR, "REAL", os.listdir(os.path.join(TRAIN_DIR, "REAL"))[0]))
    w, h = sample_img.size
    print(f"    图片尺寸: {w} × {h} 像素")
    print(f"    图片模式: {sample_img.mode}")

    return w, h


def plot_frequency_analysis():
    """图6：频域分析对比（高级可视化）"""
    print("[6/6] 生成频域分析对比图...")

    real_images = load_random_images(os.path.join(TRAIN_DIR, "REAL"), n=500, seed=42)
    fake_images = load_random_images(os.path.join(TRAIN_DIR, "FAKE"), n=500, seed=42)

    def compute_avg_spectrum(images):
        """计算平均频谱"""
        spectrums = []
        for img in images:
            gray = np.mean(img, axis=2)  # 转灰度
            f = np.fft.fft2(gray)
            fshift = np.fft.fftshift(f)
            magnitude = np.log1p(np.abs(fshift))
            spectrums.append(magnitude)
        return np.mean(spectrums, axis=0)

    real_spectrum = compute_avg_spectrum(real_images)
    fake_spectrum = compute_avg_spectrum(fake_images)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    im0 = axes[0].imshow(real_spectrum, cmap='hot')
    axes[0].set_title('真实图片 — 平均频谱', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(fake_spectrum, cmap='hot')
    axes[1].set_title('AI生成图片 — 平均频谱', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    diff = np.abs(real_spectrum - fake_spectrum)
    im2 = axes[2].imshow(diff, cmap='coolwarm')
    axes[2].set_title('频谱差异', fontsize=12, fontweight='bold')
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    fig.suptitle("频域分析 — 真实图片 vs AI生成图片", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "05_frequency_analysis.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("    [OK] 已保存 05_frequency_analysis.png")


if __name__ == "__main__":
    print("=" * 60)
    print("  CIFAKE 数据集探索与可视化")
    print("=" * 60)
    print()

    plot_sample_images()
    stats = plot_dataset_statistics()
    plot_image_size_info()
    plot_rgb_histogram()
    plot_pixel_mean_std()
    plot_frequency_analysis()

    print()
    print("=" * 60)
    print("  所有图表已生成完毕！")
    print(f"  保存位置: {OUTPUT_DIR}")
    print("=" * 60)
