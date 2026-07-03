"""
AI 生成图片检测 — 交互式演示程序
可以选择图片进行实时检测，判断是真实图片还是AI生成的
"""

import os
import sys
import random
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import numpy as np

# 设置环境变量，避免 TF 输出太多日志
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "outputs", "models")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
IMG_SIZE = 64


class CIFAKEDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI 生成图片检测系统 — CIFAKE Detector")
        self.root.geometry("750x680")
        self.root.resizable(False, False)
        self.root.configure(bg="#1a1a2e")

        # 加载模型
        self.model = None
        self.load_model()

        # 创建界面
        self.create_ui()

    def load_model(self):
        """加载训练好的模型"""
        model_path = os.path.join(MODEL_DIR, "cifake_efficientnet.keras")
        if not os.path.exists(model_path):
            print(f"[!!] Model not found: {model_path}")
            sys.exit(1)
        print("[OK] Loading model...")
        self.model = keras.models.load_model(model_path)
        print("[OK] Model loaded successfully!")

    def create_ui(self):
        """创建GUI界面"""
        # ===== 标题 =====
        title_frame = tk.Frame(self.root, bg="#1a1a2e")
        title_frame.pack(pady=(15, 5))

        tk.Label(title_frame, text="AI 生成图片检测系统",
                 font=("Microsoft YaHei", 20, "bold"),
                 fg="#e94560", bg="#1a1a2e").pack()
        tk.Label(title_frame, text="CIFAKE Detector  |  ResNet50 + Transfer Learning",
                 font=("Consolas", 10), fg="#888", bg="#1a1a2e").pack()
        tk.Label(title_frame, text="Dataset: CIFAKE (based on CIFAR-10, 32x32px)  |  Test Accuracy: 94.9%  |  AUC: 0.989",
                 font=("Consolas", 9), fg="#555", bg="#1a1a2e").pack()

        # ===== 按钮区 =====
        btn_frame = tk.Frame(self.root, bg="#1a1a2e")
        btn_frame.pack(pady=10)

        style = ttk.Style()
        style.theme_use('clam')
        style.configure("Custom.TButton",
                        font=("Microsoft YaHei", 11),
                        padding=(15, 8))

        btn_select = ttk.Button(btn_frame, text="  选择图片检测  ",
                                style="Custom.TButton",
                                command=self.select_image)
        btn_select.pack(side=tk.LEFT, padx=8)

        btn_random_real = ttk.Button(btn_frame, text="  随机真实图片  ",
                                     style="Custom.TButton",
                                     command=lambda: self.random_test("REAL"))
        btn_random_real.pack(side=tk.LEFT, padx=8)

        btn_random_fake = ttk.Button(btn_frame, text="  随机AI图片  ",
                                     style="Custom.TButton",
                                     command=lambda: self.random_test("FAKE"))
        btn_random_fake.pack(side=tk.LEFT, padx=8)

        btn_batch = ttk.Button(btn_frame, text="  批量随机测试  ",
                               style="Custom.TButton",
                               command=self.batch_test)
        btn_batch.pack(side=tk.LEFT, padx=8)

        # ===== 图片显示区 =====
        img_frame = tk.Frame(self.root, bg="#16213e", bd=2, relief=tk.GROOVE)
        img_frame.pack(pady=10, padx=20)

        self.canvas = tk.Canvas(img_frame, width=256, height=256,
                                bg="#0f3460", highlightthickness=0)
        self.canvas.pack(padx=20, pady=20)

        # 初始文字
        self.canvas.create_text(128, 128, text="请选择图片\n或点击随机测试",
                                fill="#888", font=("Microsoft YaHei", 14),
                                justify=tk.CENTER)

        # ===== 结果显示区 =====
        result_frame = tk.Frame(self.root, bg="#1a1a2e")
        result_frame.pack(pady=5)

        self.result_label = tk.Label(result_frame, text="等待检测...",
                                     font=("Microsoft YaHei", 18, "bold"),
                                     fg="#888", bg="#1a1a2e")
        self.result_label.pack()

        self.confidence_label = tk.Label(result_frame, text="",
                                         font=("Microsoft YaHei", 12),
                                         fg="#888", bg="#1a1a2e")
        self.confidence_label.pack()

        self.detail_label = tk.Label(result_frame, text="",
                                     font=("Consolas", 10),
                                     fg="#555", bg="#1a1a2e")
        self.detail_label.pack(pady=(5, 0))

        # ===== 批量测试结果区 =====
        self.batch_frame = tk.Frame(self.root, bg="#1a1a2e")
        self.batch_frame.pack(pady=5, padx=20, fill=tk.X)

        self.batch_label = tk.Label(self.batch_frame, text="",
                                    font=("Microsoft YaHei", 10),
                                    fg="#aaa", bg="#1a1a2e",
                                    justify=tk.LEFT, wraplength=700)
        self.batch_label.pack()

    def predict_image(self, img_path):
        """对单张图片进行预测"""
        img = Image.open(img_path).convert('RGB')
        img_resized = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img_resized).astype('float32')
        img_array = np.expand_dims(img_array, axis=0)

        prediction = self.model.predict(img_array, verbose=0)[0][0]
        # 注意: class_names 按字母排序 FAKE=0, REAL=1
        # prediction 接近 0 = FAKE, 接近 1 = REAL
        is_real = prediction >= 0.5
        confidence = prediction if is_real else (1 - prediction)

        return is_real, confidence, prediction

    def display_image(self, img_path):
        """在canvas中显示图片"""
        img = Image.open(img_path).convert('RGB')
        orig_w, orig_h = img.size
        # 使用 LANCZOS 平滑插值，避免像素化锯齿
        img_display = img.resize((256, 256), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(img_display)
        self.canvas.delete("all")
        self.canvas.create_image(128, 128, image=self.photo)
        # 右下角显示原始分辨率
        self.canvas.create_text(250, 248, text=f"{orig_w}x{orig_h}",
                                fill="#aaa", font=("Consolas", 8), anchor=tk.SE)

    def show_result(self, is_real, confidence, raw_pred):
        """显示预测结果"""
        if is_real:
            self.result_label.config(
                text="  REAL - 真实图片  ",
                fg="#2ecc71"
            )
        else:
            self.result_label.config(
                text="  FAKE - AI 生成  ",
                fg="#e74c3c"
            )

        conf_pct = confidence * 100
        self.confidence_label.config(
            text=f"置信度: {conf_pct:.1f}%",
            fg="#f0f0f0"
        )
        self.detail_label.config(
            text=f"Raw output: {raw_pred:.4f}  |  Threshold: 0.5  |  {'REAL' if is_real else 'FAKE'}",
            fg="#666"
        )

    def select_image(self):
        """打开文件选择对话框"""
        filetypes = [
            ("Image files", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"),
            ("All files", "*.*")
        ]
        filepath = filedialog.askopenfilename(
            title="选择要检测的图片",
            filetypes=filetypes
        )
        if filepath:
            self.display_image(filepath)
            is_real, confidence, raw_pred = self.predict_image(filepath)
            self.show_result(is_real, confidence, raw_pred)
            self.batch_label.config(text=f"File: {os.path.basename(filepath)}")

    def random_test(self, category="REAL"):
        """从测试集中随机选一张图片测试"""
        test_dir = os.path.join(DATASET_DIR, "test", category)
        if not os.path.exists(test_dir):
            self.result_label.config(text="Test data not found!", fg="#e74c3c")
            return

        files = [f for f in os.listdir(test_dir)
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not files:
            return

        chosen = random.choice(files)
        filepath = os.path.join(test_dir, chosen)

        self.display_image(filepath)
        is_real, confidence, raw_pred = self.predict_image(filepath)
        self.show_result(is_real, confidence, raw_pred)

        correct = (is_real and category == "REAL") or (not is_real and category == "FAKE")
        status = "CORRECT" if correct else "WRONG"
        status_color = "#2ecc71" if correct else "#e74c3c"

        self.batch_label.config(
            text=f"File: {chosen}  |  True label: {category}  |  Prediction: {status}",
            fg=status_color
        )

    def batch_test(self):
        """批量随机测试20张图片"""
        results = {"correct": 0, "total": 0, "details": []}

        for category in ["REAL", "FAKE"]:
            test_dir = os.path.join(DATASET_DIR, "test", category)
            files = [f for f in os.listdir(test_dir)
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            selected = random.sample(files, min(10, len(files)))

            for fname in selected:
                filepath = os.path.join(test_dir, fname)
                is_real, confidence, _ = self.predict_image(filepath)
                correct = (is_real and category == "REAL") or (not is_real and category == "FAKE")
                results["total"] += 1
                if correct:
                    results["correct"] += 1
                results["details"].append(
                    f"{'O' if correct else 'X'} {category:4s} | {fname}"
                )

        acc = results["correct"] / results["total"] * 100
        self.result_label.config(
            text=f"  Batch: {results['correct']}/{results['total']}  ",
            fg="#f39c12"
        )
        self.confidence_label.config(
            text=f"batch accuracy: {acc:.1f}%",
            fg="#f0f0f0"
        )
        self.detail_label.config(text="")

        detail_text = f"batch test: {results['correct']}/{results['total']} ({acc:.1f}%)\n"
        detail_text += " | ".join(results["details"][:10])
        if len(results["details"]) > 10:
            detail_text += "\n" + " | ".join(results["details"][10:])
        self.batch_label.config(text=detail_text, fg="#aaa")


def main():
    print("=" * 50)
    print("  CIFAKE Detector - Interactive Demo")
    print("=" * 50)

    root = tk.Tk()
    app = CIFAKEDetectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
