# CIFAKE 真假图片检测系统 (基于 ResNet50 迁移学习)

本项目是《数据挖掘与机器学习》课程设计作品，旨在利用深度学习网络检测由 AIGC（人工智能生成内容，如 Stable Diffusion）生成的合成图像与真实自然照片的差异。

## 1. 项目简介
- **数据集**：CIFAKE (包含 120,000 张 32x32 像素图像，REAL 与 FAKE 各占 50%)
- **核心模型**：基于 ImageNet 预训练的 ResNet50 卷积基进行迁移学习
- **优化策略**：两阶段训练微调、批归一化 (Batch Normalization)、Dropout (0.3)、在线数据增强 (水平翻转/旋转)
- **主要成绩**：在测试集上实现 **94.9%** 的分类准确率，决策边界高度自信

## 2. 目录结构说明
```text
├── src/
│   ├── data_exploration.py     # 空域、频域数据探索与可视化
│   ├── train.py                # 两阶段迁移学习模型训练
│   ├── evaluate.py             # 测试集评估与多维度指标计算
│   └── predict_demo.py         # 基于 Tkinter 的交互式 GUI 演示程序
├── outputs/
│   └── figures/                # 数据特征及训练收敛图表
├── README.md                   # 项目说明文档
└── .gitignore                  # Git 忽略配置
```

## 3. 核心效果与分析
* **收敛极快**：利用 ImageNet 预训练权重作为底层特征提取器，两阶段微调在第 20 个 Epoch 稳定收敛。
* **双端均衡**：测试集 FAKE 召回率达 95.73%，REAL 召回率达 94.07%，无偏科倾向。
* **GUI 实时演示**：实现直观的图形化测试工具，支持自选本地图片进行真伪判定及置信度输出。

## 4. 运行方法
### 4.1 安装依赖
```bash
pip install -r requirements.txt
```
> 核心依赖项：`tensorflow>=2.5.0`, `matplotlib`, `numpy`, `pillow`, `scikit-learn`, `seaborn`

### 4.2 运行交互式测试界面 (GUI)
```bash
python src/predict_demo.py
```
