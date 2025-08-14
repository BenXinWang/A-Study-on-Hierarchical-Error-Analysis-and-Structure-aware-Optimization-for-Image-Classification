#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from torchvision.datasets import CIFAR100
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from pathlib import Path
from datetime import datetime

def get_device():
    """配置设备，优先使用MPS"""
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("使用 MPS 后端进行加速")
    else:
        device = torch.device("cpu")
        print("MPS 不可用，使用 CPU")
    return device

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.resnet import ModifiedResNet50

def print_checkpoint_info(checkpoint):
    """打印检查点信息"""
    print('\n检查点信息:')
    print('-' * 30)
    
    if 'epoch' in checkpoint:
        print(f'训练轮数: {checkpoint["epoch"]}')
    
    if 'val_acc' in checkpoint:
        print(f'保存时的验证准确率: {checkpoint["val_acc"]*100:.2f}%')
    
    if 'history' in checkpoint:
        history = checkpoint['history']
        if 'val_acc' in history and len(history['val_acc']) > 0:
            best_val_acc = max(history['val_acc'])
            print(f'历史最佳验证准确率: {best_val_acc*100:.2f}%')
            print(f'最后5轮验证准确率: {[f"{acc*100:.2f}%" for acc in history["val_acc"][-5:]]}')
    
    print('-' * 30)

def save_predictions(predictions_df, save_path):
    """保存预测结果到CSV文件
    
    Args:
        predictions_df (pd.DataFrame): 包含预测结果的DataFrame
        save_path (Path): 保存路径
    """
    # 确保目录存在
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 保存预测结果
    predictions_df.to_csv(save_path, index=False)
    print(f"\n预测结果已保存到: {save_path}")

def plot_confusion_matrix(cm, classes, save_path):
    """绘制并保存混淆矩阵
    
    Args:
        cm (np.ndarray): 混淆矩阵
        classes (list): 类别名称列表
        save_path (Path): 保存路径
    """
    # 确保目录存在
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 创建图形
    plt.figure(figsize=(20, 20))
    
    # 绘制混淆矩阵
    sns.heatmap(
        cm,
        xticklabels=classes,
        yticklabels=classes,
        annot=True,
        fmt='d',
        cmap='Blues'
    )
    
    # 设置标签
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图形
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n混淆矩阵已保存到: {save_path}")

def main(args):
    # 1. 设置设备
    device = get_device()
    
    # 2. 准备测试数据
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    test_dataset = CIFAR100(
        root='./data',
        train=False,
        transform=transform,
        download=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # 3. 加载训练好的模型
    model = ModifiedResNet50()
    checkpoint = torch.load(args.checkpoint_path)
    print_checkpoint_info(checkpoint)  # 打印检查点信息
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()  # 设置为评估模式
    
    # 4. 在测试集上进行预测
    all_targets = []
    all_predictions = []
    all_probabilities = []
    
    with torch.no_grad():  # 不计算梯度
        for images, targets in tqdm(test_loader, desc="Testing"):
            images, targets = images.to(device), targets.to(device)
            
            # 前向传播得到预测结果
            outputs = model(images)
            probabilities = torch.softmax(outputs['logits'], dim=1)
            predicted = probabilities.argmax(dim=1)
            
            # 收集结果
            all_targets.extend(targets.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_probabilities.extend(probabilities.max(dim=1)[0].cpu().numpy())
    
    # 转换为numpy数组
    all_targets = np.array(all_targets)
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    
    # 5. 计算评估指标
    # 5.1 计算准确率
    accuracy = 100. * (all_predictions == all_targets).mean()
    print('\n' + '='*50)
    print(f'测试集准确率: {accuracy:.2f}%')
    print('='*50)
    
    # 5.2 计算混淆矩阵
    cm = confusion_matrix(all_targets, all_predictions)
    
    # 6. 保存结果
    if args.save_dir:
        save_dir = Path(args.save_dir)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 6.1 保存预测结果
        predictions_df = pd.DataFrame({
            'true_label': all_targets,
            'predicted_label': all_predictions,
            'confidence': all_probabilities,
            'correct': all_targets == all_predictions
        })
        save_predictions(
            predictions_df,
            save_dir / 'predictions' / f'predictions_{timestamp}.csv'
        )
        
        # 6.2 保存混淆矩阵可视化
        # 获取类别名称
        class_names = test_dataset.classes if hasattr(test_dataset, 'classes') else \
                     [str(i) for i in range(100)]
        
        plot_confusion_matrix(
            cm,
            class_names,
            save_dir / 'visualizations' / f'confusion_matrix_{timestamp}.png'
        )

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='评估模型在CIFAR-100测试集上的性能')
    parser.add_argument('--checkpoint_path', type=str, required=True,
                      help='模型检查点的路径')
    parser.add_argument('--save_dir', type=str, default='results',
                      help='保存结果的目录路径')
    args = parser.parse_args()
    main(args) 