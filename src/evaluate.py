"""
模型评估脚本
生成课程报告第三章所需的所有评估图表和指标
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve
)
from PIL import Image

# ============ 配置 ============
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

IMG_SIZE_RESIZED = 64
BATCH_SIZE = 64


def load_test_data():
    """加载测试集"""
    print("[>>] 加载测试集...")
    test_ds = keras.utils.image_dataset_from_directory(
        os.path.join(DATASET_DIR, "test"),
        image_size=(IMG_SIZE_RESIZED, IMG_SIZE_RESIZED),
        batch_size=BATCH_SIZE,
        label_mode='binary',
        shuffle=False
    )
    class_names = test_ds.class_names
    print(f"   类别: {class_names}")
    return test_ds, class_names


def get_predictions(model, test_ds):
    """获取模型在测试集上的预测结果"""
    print("[>>] 生成预测结果...")
    y_pred_proba = model.predict(test_ds, verbose=1).flatten()
    y_pred = (y_pred_proba >= 0.5).astype(int)

    y_true = np.concatenate([labels.numpy().flatten() for _, labels in test_ds])
    y_true = y_true.astype(int)

    return y_true, y_pred, y_pred_proba


def plot_confusion_matrix(y_true, y_pred, class_names):
    """图7：混淆矩阵"""
    print("\n[1/5] 生成混淆矩阵...")
    cm = confusion_matrix(y_true, y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # 左图：数值混淆矩阵
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[0], annot_kws={"size": 16})
    axes[0].set_title('混淆矩阵（数量）', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('真实标签', fontsize=12)
    axes[0].set_xlabel('预测标签', fontsize=12)

    # 右图：百分比混淆矩阵
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap='Greens',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[1], annot_kws={"size": 16})
    axes[1].set_title('混淆矩阵（百分比 %）', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('真实标签', fontsize=12)
    axes[1].set_xlabel('预测标签', fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, "07_confusion_matrix.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] 已保存 07_confusion_matrix.png")

    return cm


def plot_classification_metrics(y_true, y_pred, class_names):
    """图8：分类指标汇总"""
    print("[2/5] 生成分类指标图...")

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

    # 打印报告
    print("\n" + "=" * 50)
    print(classification_report(y_true, y_pred, target_names=class_names))
    print("=" * 50)

    # 绘制指标柱状图
    metrics = ['precision', 'recall', 'f1-score']
    metric_names_cn = ['精确率 (Precision)', '召回率 (Recall)', 'F1值 (F1-Score)']

    fig, ax = plt.subplots(figsize=(10, 5.5))

    x = np.arange(len(class_names))
    width = 0.25

    for i, (metric, name_cn) in enumerate(zip(metrics, metric_names_cn)):
        values = [report[cn][metric] for cn in class_names]
        bars = ax.bar(x + i * width, values, width, label=name_cn)
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)

    ax.set_ylabel('分数', fontsize=12)
    ax.set_title('各类别分类指标对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(class_names, fontsize=11)
    ax.legend(fontsize=10, loc='lower right')
    ax.set_ylim([0.8, 1.05])
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, "08_classification_metrics.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] 已保存 08_classification_metrics.png")

    # 保存指标到文件
    overall = {
        'accuracy': report['accuracy'],
        'macro_precision': report['macro avg']['precision'],
        'macro_recall': report['macro avg']['recall'],
        'macro_f1': report['macro avg']['f1-score'],
    }
    for cn in class_names:
        overall[f'{cn}_precision'] = report[cn]['precision']
        overall[f'{cn}_recall'] = report[cn]['recall']
        overall[f'{cn}_f1'] = report[cn]['f1-score']

    metrics_path = os.path.join(OUTPUT_DIR, "evaluation_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(overall, f, indent=2)
    print(f"   [>>] 指标已保存: {metrics_path}")

    return report


def plot_roc_curve(y_true, y_pred_proba):
    """图9：ROC曲线"""
    print("[3/5] 生成ROC曲线...")

    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # 左图：ROC曲线
    axes[0].plot(fpr, tpr, color='#e74c3c', lw=2.5, label=f'ROC曲线 (AUC = {roc_auc:.4f})')
    axes[0].plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label='随机分类器')
    axes[0].fill_between(fpr, tpr, alpha=0.15, color='#e74c3c')
    axes[0].set_xlim([0.0, 1.0])
    axes[0].set_ylim([0.0, 1.05])
    axes[0].set_xlabel('假正率 (FPR)', fontsize=12)
    axes[0].set_ylabel('真正率 (TPR)', fontsize=12)
    axes[0].set_title('ROC 曲线', fontsize=14, fontweight='bold')
    axes[0].legend(loc="lower right", fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # 右图：Precision-Recall 曲线
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    pr_auc = auc(recall, precision)

    axes[1].plot(recall, precision, color='#3498db', lw=2.5, label=f'PR曲线 (AUC = {pr_auc:.4f})')
    axes[1].fill_between(recall, precision, alpha=0.15, color='#3498db')
    axes[1].set_xlim([0.0, 1.0])
    axes[1].set_ylim([0.0, 1.05])
    axes[1].set_xlabel('召回率 (Recall)', fontsize=12)
    axes[1].set_ylabel('精确率 (Precision)', fontsize=12)
    axes[1].set_title('Precision-Recall 曲线', fontsize=14, fontweight='bold')
    axes[1].legend(loc="lower left", fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, "09_roc_pr_curves.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [OK] 已保存 09_roc_pr_curves.png (AUC = {roc_auc:.4f})")


def plot_prediction_distribution(y_true, y_pred_proba):
    """图10：预测概率分布"""
    print("[4/5] 生成预测概率分布图...")

    fig, ax = plt.subplots(figsize=(10, 5))

    real_proba = y_pred_proba[y_true == 0]
    fake_proba = y_pred_proba[y_true == 1]

    ax.hist(real_proba, bins=50, alpha=0.7, color='#2ecc71', label='真实图片 (REAL)', density=True)
    ax.hist(fake_proba, bins=50, alpha=0.7, color='#e74c3c', label='AI生成图片 (FAKE)', density=True)
    ax.axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='决策边界 (0.5)')

    ax.set_xlabel('预测概率（越高越倾向于预测为FAKE）', fontsize=12)
    ax.set_ylabel('密度', fontsize=12)
    ax.set_title('模型预测概率分布', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, "10_prediction_distribution.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] 已保存 10_prediction_distribution.png")


def plot_misclassified_samples(model, test_ds, class_names, y_true, y_pred, y_pred_proba):
    """图11：错误分类样本展示"""
    print("[5/5] 生成错误分类样本图...")

    # 收集所有测试图片
    all_images = []
    for images, _ in test_ds:
        all_images.append(images.numpy())
    all_images = np.concatenate(all_images, axis=0)

    # 找到错误分类的样本
    misclassified_idx = np.where(y_true != y_pred)[0]
    print(f"   错误分类样本数: {len(misclassified_idx)} / {len(y_true)}")

    if len(misclassified_idx) == 0:
        print("   没有错误分类的样本！")
        return

    # 选取最多16个错误样本（按置信度排序，选最"自信但错误"的）
    confidence_when_wrong = np.abs(y_pred_proba[misclassified_idx] - 0.5)
    sorted_idx = np.argsort(-confidence_when_wrong)  # 降序
    show_idx = misclassified_idx[sorted_idx[:16]]

    n_show = len(show_idx)
    cols = min(4, n_show)
    rows = (n_show + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.2 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes[np.newaxis, :]
    elif cols == 1:
        axes = axes[:, np.newaxis]

    for i, idx in enumerate(show_idx):
        r, c = i // cols, i % cols
        img = all_images[idx].astype(np.uint8)
        axes[r, c].imshow(img)
        true_label = class_names[y_true[idx]]
        pred_label = class_names[y_pred[idx]]
        prob = y_pred_proba[idx]
        axes[r, c].set_title(
            f"真实: {true_label}\n预测: {pred_label}\n置信度: {prob:.3f}",
            fontsize=9, color='red', fontweight='bold'
        )
        axes[r, c].axis('off')

    # 隐藏多余的子图
    for i in range(n_show, rows * cols):
        r, c = i // cols, i % cols
        axes[r, c].axis('off')

    fig.suptitle("错误分类样本展示（按模型置信度排序）", fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, "11_misclassified_samples.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] 已保存 11_misclassified_samples.png")


if __name__ == "__main__":
    print("=" * 60)
    print("  CIFAKE 检测模型 — 详细评估")
    print("=" * 60)
    print()

    # 1. 加载模型
    model_path = os.path.join(MODEL_DIR, "cifake_efficientnet.keras")
    if not os.path.exists(model_path):
        print(f"[!!] 模型文件不存在: {model_path}")
        print("   请先运行 train.py 训练模型！")
        exit(1)

    print(f"[>>] 加载模型: {model_path}")
    model = keras.models.load_model(model_path)

    # 2. 加载测试数据
    test_ds, class_names = load_test_data()

    # 3. 获取预测结果
    y_true, y_pred, y_pred_proba = get_predictions(model, test_ds)

    # 4. 生成所有评估图表
    print("\n[>>] 开始生成评估图表...")
    cm = plot_confusion_matrix(y_true, y_pred, class_names)
    report = plot_classification_metrics(y_true, y_pred, class_names)
    plot_roc_curve(y_true, y_pred_proba)
    plot_prediction_distribution(y_true, y_pred_proba)
    plot_misclassified_samples(model, test_ds, class_names, y_true, y_pred, y_pred_proba)

    # 5. 打印总结
    print("\n" + "=" * 60)
    print("  [>>] 评估总结")
    print("=" * 60)
    print(f"  准确率 (Accuracy):   {report['accuracy']:.4f}")
    print(f"  精确率 (Precision):  {report['macro avg']['precision']:.4f}")
    print(f"  召回率 (Recall):     {report['macro avg']['recall']:.4f}")
    print(f"  F1值 (F1-Score):     {report['macro avg']['f1-score']:.4f}")
    print(f"  错误样本数:          {np.sum(y_true != y_pred)} / {len(y_true)}")
    print()
    print(f"  所有图表已保存到: {FIGURE_DIR}")
    print("=" * 60)
