import torch
import torch.nn as nn
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from trainer import BaselineTrainer
from models.resnet import ModifiedResNet50
import argparse

def main(args):
    # 训练配置
    config = {
        'data_dir': './data',
        'save_dir': './checkpoints',
        'batch_size': 128,
        'learning_rate': 0.05,      # 使用较小的初始学习率
        'backbone_lr': 0.005,       # 主干网络学习率也相应调整
        'weight_decay': 5e-4,      # SGD的权重衰减
        'epochs': args.epochs,
        'num_workers': 4,
        'optimizer_type': 'sgd',   # 使用SGD优化器
        'momentum': 0.9,          # 动量参数
        'nesterov': True,          # 使用Nesterov动量
        'lr_scheduler': 'cosine',  # 使用cosine学习率调度器
        'min_lr': 1e-6,           # cosine调度器的最小学习率
        'dropout_rate': 0.4,
        'label_smoothing': 0.1,
        'use_cutout': True,        # 启用Cutout
        'use_mixup': True,         # 启用MixUp
        'mixup_alpha': 0.4,        # MixUp的alpha参数
        'mixup_prob': 0.8,         # MixUp的应用概率
        'early_stopping_patience': args.patience  # 早停耐心值
    }
    
    # 创建模型
    model = ModifiedResNet50(
        mode='subclass_only',
        dropout_rate=config['dropout_rate']  # 从配置中获取dropout率
    )
    
    # 创建训练器
    trainer = BaselineTrainer(model, config)
    
    # 开始训练
    best_acc = trainer.train()
    print(f"\nTraining completed! Best validation accuracy: {best_acc*100:.2f}%")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50, help='number of epochs to train')
    parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
    args = parser.parse_args()
    main(args) 