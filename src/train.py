"""
模型训练脚本
使用 TensorFlow/Keras + ResNet50 进行迁移学习
完成 REAL vs FAKE 图片二分类
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from tensorflow.keras.applications import ResNet50
import matplotlib.pyplot as plt
import matplotlib

# ============ 配置 ============
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ============ 超参数 ============
IMG_SIZE = 32           # CIFAKE 原始尺寸
IMG_SIZE_RESIZED = 64   # 放大到64×64以获得更好效果
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-5
FINE_TUNE_EPOCHS = 5
SEED = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)


def create_datasets():
    """创建训练集、验证集和测试集"""
    print("[>>] 加载数据集...")

    # 从训练集中划分出10%作为验证集
    train_ds = keras.utils.image_dataset_from_directory(
        os.path.join(DATASET_DIR, "train"),
        validation_split=0.1,
        subset="training",
        seed=SEED,
        image_size=(IMG_SIZE_RESIZED, IMG_SIZE_RESIZED),
        batch_size=BATCH_SIZE,
        label_mode='binary'
    )

    val_ds = keras.utils.image_dataset_from_directory(
        os.path.join(DATASET_DIR, "train"),
        validation_split=0.1,
        subset="validation",
        seed=SEED,
        image_size=(IMG_SIZE_RESIZED, IMG_SIZE_RESIZED),
        batch_size=BATCH_SIZE,
        label_mode='binary'
    )

    test_ds = keras.utils.image_dataset_from_directory(
        os.path.join(DATASET_DIR, "test"),
        image_size=(IMG_SIZE_RESIZED, IMG_SIZE_RESIZED),
        batch_size=BATCH_SIZE,
        label_mode='binary',
        shuffle=False   # 测试集不打乱，方便后续分析
    )

    class_names = train_ds.class_names
    print(f"   类别: {class_names}")
    print(f"   类别映射: 0 = {class_names[0]}, 1 = {class_names[1]}")

    # 预取优化
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


def build_model():
    """构建 ResNet50 迁移学习模型"""
    print("[>>]  构建模型...")

    # 数据增强层
    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="data_augmentation")

    # 加载预训练的 ResNet50（不包含顶层分类器）
    base_model = ResNet50(
        include_top=False,
        weights='imagenet',
        input_shape=(IMG_SIZE_RESIZED, IMG_SIZE_RESIZED, 3)
    )
    # 第一阶段：冻结预训练层，只训练新加的分类头
    base_model.trainable = False

    # 构建完整模型
    inputs = keras.Input(shape=(IMG_SIZE_RESIZED, IMG_SIZE_RESIZED, 3))
    x = data_augmentation(inputs)
    x = keras.applications.resnet.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = keras.Model(inputs, outputs, name="CIFAKE_Detector")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.summary()
    return model, base_model


def train_model(model, base_model, train_ds, val_ds):
    """训练模型（两阶段：先训练分类头，再微调部分底层）"""

    # ========== 阶段一：训练分类头 ==========
    print("\n" + "=" * 60)
    print("  阶段一：训练分类头（冻结ResNet50）")
    print("=" * 60)

    cb_list = [
        callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor='val_loss'),
        callbacks.ReduceLROnPlateau(factor=0.5, patience=2, monitor='val_loss', verbose=1),
    ]

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=cb_list,
        verbose=1
    )

    # ========== 阶段二：微调 ==========
    print("\n" + "=" * 60)
    print("  阶段二：微调 ResNet50 顶部层")
    print("=" * 60)

    # 解冻 ResNet50 的最后 20 层
    base_model.trainable = True
    for layer in base_model.layers[:-20]:
        layer.trainable = False

    # 用更低的学习率重新编译
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=cb_list,
        verbose=1
    )

    # 合并两阶段的训练历史
    history = {}
    for key in history1.history:
        history[key] = history1.history[key] + history2.history[key]

    return history


def plot_training_history(history):
    """绘制训练过程曲线"""
    print("\n[>>] 绘制训练曲线...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs_range = range(1, len(history['loss']) + 1)
    phase1_end = len(history['loss']) - FINE_TUNE_EPOCHS

    # Loss 曲线
    axes[0].plot(epochs_range, history['loss'], 'b-o', markersize=4, label='训练损失', linewidth=2)
    axes[0].plot(epochs_range, history['val_loss'], 'r-s', markersize=4, label='验证损失', linewidth=2)
    axes[0].axvline(x=phase1_end, color='gray', linestyle='--', alpha=0.7, label='开始微调')
    axes[0].set_title('损失函数变化曲线', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # Accuracy 曲线
    axes[1].plot(epochs_range, history['accuracy'], 'b-o', markersize=4, label='训练准确率', linewidth=2)
    axes[1].plot(epochs_range, history['val_accuracy'], 'r-s', markersize=4, label='验证准确率', linewidth=2)
    axes[1].axvline(x=phase1_end, color='gray', linestyle='--', alpha=0.7, label='开始微调')
    axes[1].set_title('准确率变化曲线', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0.5, 1.0])

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, "06_training_curves.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] 已保存 06_training_curves.png")


def save_model_and_history(model, history):
    """保存模型和训练历史"""
    # 保存模型
    model_path = os.path.join(MODEL_DIR, "cifake_efficientnet.keras")
    model.save(model_path)
    print(f"   [>>] 模型已保存: {model_path}")

    # 保存训练历史
    history_path = os.path.join(MODEL_DIR, "training_history.json")
    # 将numpy类型转为python类型
    history_serializable = {}
    for key, values in history.items():
        history_serializable[key] = [float(v) for v in values]
    with open(history_path, 'w') as f:
        json.dump(history_serializable, f, indent=2)
    print(f"   [>>] 训练历史已保存: {history_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("  CIFAKE 检测模型训练")
    print("  模型: ResNet50 (迁移学习)")
    print("  框架: TensorFlow / Keras")
    print("=" * 60)

    # 检测GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"[>>] 检测到 GPU: {gpus}")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("[!!]  未检测到 GPU，将使用 CPU 训练（速度较慢但可以完成）")

    print()

    # 1. 加载数据
    train_ds, val_ds, test_ds, class_names = create_datasets()

    # 2. 构建模型
    model, base_model = build_model()

    # 3. 训练
    history = train_model(model, base_model, train_ds, val_ds)

    # 4. 绘制训练曲线
    plot_training_history(history)

    # 5. 保存模型
    save_model_and_history(model, history)

    # 6. 快速测试集评估
    print("\n[>>] 测试集快速评估:")
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)
    print(f"   测试损失: {test_loss:.4f}")
    print(f"   测试准确率: {test_acc:.4f}")

    print("\n" + "=" * 60)
    print("  训练完成！请运行 evaluate.py 进行详细评估")
    print("=" * 60)
