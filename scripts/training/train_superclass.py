#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, random_split, Subset
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import pickle
from pathlib import Path
import os
import json
import argparse
from datetime import datetime
import matplotlib.pyplot as plt
from tqdm import tqdm

# 导入自定义模块
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.resnet import ModifiedResNet50
from models.transforms import Cutout, MixUp

class SuperclassDataset:
    """超类数据集包装器"""
    def __init__(self, original_dataset, fine_to_coarse_mapping):
        self.dataset = original_dataset
        self.fine_to_coarse = fine_to_coarse_mapping
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        image, fine_label = self.dataset[idx]
        coarse_label = self.fine_to_coarse[fine_label]
        return image, coarse_label

def load_cifar100_superclass_mapping(data_root='./data'):
    """加载CIFAR-100超类映射"""
    # 确保使用绝对路径
    if not os.path.isabs(data_root):
        # 获取当前脚本所在目录的上级目录的上级目录（项目根目录）
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.join(current_dir, '..', '..')
        data_root = os.path.join(project_root, 'data')
    
    meta_file = os.path.join(data_root, 'cifar-100-python', 'meta')
    
    with open(meta_file, 'rb') as f:
        meta = pickle.load(f)
        fine_names = meta['fine_label_names']
        coarse_names = meta['coarse_label_names']
    
    # 从训练数据中获取映射关系
    train_file = os.path.join(data_root, 'cifar-100-python', 'train')
    with open(train_file, 'rb') as f:
        train_data = pickle.load(f, encoding='bytes')
        fine_labels = train_data[b'fine_labels']
        coarse_labels = train_data[b'coarse_labels']
    
    # 创建细类到粗类的映射
    fine_to_coarse = {}
    for fine_idx, coarse_idx in zip(fine_labels, coarse_labels):
        if fine_idx not in fine_to_coarse:
            fine_to_coarse[fine_idx] = coarse_idx
    
    print(f"加载了 {len(fine_names)} 个细类和 {len(coarse_names)} 个粗类")
    
    return fine_to_coarse, coarse_names

class SuperclassTrainerPartialFreeze:
    """超类分类头训练器 - 保守的部分冻结策略（只解冻最后一层Layer4）"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        
        # 生成时间戳
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 加载超类映射
        self.fine_to_coarse, self.coarse_names = load_cifar100_superclass_mapping(config['data_dir'])
        print(f"加载了 {len(self.coarse_names)} 个超类")
        
        # 初始化模型
        self._setup_model()
        
        # 初始化优化器和调度器
        self._setup_optimizer()
        
        # 初始化数据加载器
        self._setup_dataloaders()
        
        # 初始化损失函数 - 和子类训练一致
        self.criterion = nn.CrossEntropyLoss(label_smoothing=config.get('label_smoothing', 0.1))
        
        # 创建保存目录
        self.save_dir = Path(config['save_dir'])
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # 为当前训练创建专门的目录
        self.train_dir = self.save_dir / f'superclass_partial_freeze_{self.timestamp}'
        self.train_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建TensorBoard日志目录
        self.log_dir = self.train_dir / 'logs'
        self.writer = SummaryWriter(self.log_dir)
        
        # 记录训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }
        
        # 保存配置
        self.save_config()
        
        # 早停相关属性
        self.patience = config.get('early_stopping_patience', 12)
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.early_stopping = False
        
        print(f"超类训练器（部分冻结）初始化完成，使用设备: {self.device}")
    
    def _setup_model(self):
        """设置模型 - 保守的部分冻结策略"""
        # 创建超类模式的模型
        self.model = ModifiedResNet50(mode='superclass_only', 
                                    dropout_rate=self.config.get('dropout_rate', 0.4))
        
        # 加载预训练的backbone权重
        checkpoint_path = self.config.get('pretrained_checkpoint', 'checkpoints/best_checkpoint.pth')
        if os.path.exists(checkpoint_path):
            print(f"加载预训练模型: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            
            # 只加载backbone的权重，忽略分类头
            model_dict = self.model.state_dict()
            pretrained_dict = {k: v for k, v in checkpoint['model_state_dict'].items() 
                             if k in model_dict and 'subclass_head' not in k}
            model_dict.update(pretrained_dict)
            self.model.load_state_dict(model_dict)
            print(f"成功加载了 {len(pretrained_dict)} 个预训练参数")
        
        # 🔥 部分冻结策略：只解冻最后一层（Layer4）
        print("🧊 应用保守的部分冻结策略...")
        
        # 获取ResNet50的层结构
        features_children = list(self.model.features.children())
        print(f"Backbone总层数: {len(features_children)}")
        
        # 冻结前7层（0-6）：Conv1 + BN + ReLU + MaxPool + Layer1 + Layer2 + Layer3
        for i in range(7):
            layer = features_children[i]
            for param in layer.parameters():
                param.requires_grad = False
            print(f"❄️  冻结层 {i}: {layer.__class__.__name__}")
        
        # 解冻Layer4（索引7）
        layer4 = features_children[7]
        for param in layer4.parameters():
            param.requires_grad = True
        print(f"🔥 解冻层 7: {layer4.__class__.__name__} (真正的Layer4)")
        
        # 池化层（索引8）保持冻结（本来就没有参数）
        if len(features_children) > 8:
            pool_layer = features_children[8]
            print(f"❄️  保持冻结层 8: {pool_layer.__class__.__name__} (无参数)")
        
        # 统计参数
        frozen_params = sum(p.numel() for p in self.model.features.parameters() if not p.requires_grad)
        backbone_trainable_params = sum(p.numel() for p in self.model.features.parameters() if p.requires_grad)
        head_trainable_params = sum(p.numel() for p in self.model.superclass_head.parameters() if p.requires_grad)
        total_trainable_params = backbone_trainable_params + head_trainable_params
        
        print(f"📊 参数统计:")
        print(f"   冻结参数: {frozen_params:,}")
        print(f"   Backbone可训练参数: {backbone_trainable_params:,}")
        print(f"   分类头可训练参数: {head_trainable_params:,}")
        print(f"   总可训练参数: {total_trainable_params:,}")
        
        self.model.to(self.device)
    
    def _setup_optimizer(self):
        """设置优化器和学习率调度器 - 使用子类训练的成功参数"""
        # 获取可训练的backbone参数（只有Layer4）
        backbone_params = [p for p in self.model.features.parameters() if p.requires_grad]
        head_params = list(self.model.superclass_head.parameters())
        
        # 使用和子类训练完全相同的优化器配置
        self.optimizer = optim.SGD([
            {'params': backbone_params, 'lr': self.config.get('backbone_lr', 0.005), 'initial_lr': self.config.get('backbone_lr', 0.005)},
            {'params': head_params, 'lr': self.config.get('learning_rate', 0.05), 'initial_lr': self.config.get('learning_rate', 0.05)}
        ], momentum=self.config.get('momentum', 0.9),
           nesterov=self.config.get('nesterov', True),
           weight_decay=self.config.get('weight_decay', 5e-4))
        
        print(f"📚 优化器配置（复制子类训练参数）:")
        print(f"   Backbone学习率: {self.config.get('backbone_lr', 0.005)}")
        print(f"   分类头学习率: {self.config.get('learning_rate', 0.05)}")
        print(f"   动量: {self.config.get('momentum', 0.9)}")
        print(f"   Nesterov: {self.config.get('nesterov', True)}")
        print(f"   权重衰减: {self.config.get('weight_decay', 5e-4)}")
        
        # 学习率调度器 - 和子类训练完全一致
        scheduler_type = self.config.get('lr_scheduler', 'cosine')
        if scheduler_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config['epochs'],
                eta_min=self.config.get('min_lr', 1e-6)
            )
        elif scheduler_type == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.get('lr_step_size', 10),
                gamma=self.config.get('lr_gamma', 0.1)
            )
        else:
            self.scheduler = None
        
        print(f"   学习率调度器: {scheduler_type}")
        print(f"   最小学习率: {self.config.get('min_lr', 1e-6)}")
    
    def _setup_dataloaders(self):
        """设置数据加载器 - 使用子类训练的数据增强配置"""
        print("🔧 设置数据加载器（复制子类训练的数据增强策略）...")
        
        # 基础数据预处理
        basic_transform = [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ]
        
        # Cutout转换（和子类训练一致）
        cutout_transform = [
            Cutout(
                n_holes=2,           # 和子类训练一致
                length=16,           # 和子类训练一致
                p=0.7               # 和子类训练一致
            )
        ] if self.config.get('use_cutout', True) else []
        
        # 组合变换
        train_transform = transforms.Compose(
            basic_transform + [
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
            ] + cutout_transform  # Cutout需要在归一化之后应用
        )
        
        val_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        
        # 加载原始CIFAR-100训练数据集
        original_train_dataset = datasets.CIFAR100(
            root='./data',
            train=True,
            download=False,
            transform=None
        )
        
        # 分割训练集和验证集的索引 (90%训练，10%验证) - 提高验证集稳定性
        total_size = len(original_train_dataset)
        train_size = int(0.90 * total_size)
        val_size = total_size - train_size
        
        # 使用固定种子确保可重现性
        generator = torch.Generator().manual_seed(42)
        train_indices, val_indices = random_split(
            range(total_size), [train_size, val_size], generator=generator
        )
        
        print(f"数据分割: 训练集 {len(train_indices)} 样本, 验证集 {len(val_indices)} 样本")
        
        # 创建训练集
        train_dataset_with_transform = datasets.CIFAR100(
            root='./data',
            train=True,
            download=False,
            transform=train_transform
        )
        train_superclass_dataset = SuperclassDataset(train_dataset_with_transform, self.fine_to_coarse)
        train_dataset = Subset(train_superclass_dataset, train_indices.indices)
        
        # 创建验证集
        val_dataset_with_transform = datasets.CIFAR100(
            root='./data',
            train=True,
            download=False,
            transform=val_transform
        )
        val_superclass_dataset = SuperclassDataset(val_dataset_with_transform, self.fine_to_coarse)
        val_dataset = Subset(val_superclass_dataset, val_indices.indices)
        
        # 创建数据加载器 - 和子类训练一致的配置
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=self.config.get('num_workers', 4),  # 和子类训练一致
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=self.config.get('num_workers', 4),  # 和子类训练一致
            pin_memory=True
        )
        
        print(f"数据加载器创建完成:")
        print(f"  训练集: {len(train_dataset)} 样本, {len(self.train_loader)} 批次")
        print(f"  验证集: {len(val_dataset)} 样本, {len(self.val_loader)} 批次")
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        # 初始化MixUp（和子类训练一致的参数）
        mixup = None
        if self.config.get('use_mixup', True):
            mixup = MixUp(
                alpha=self.config.get('mixup_alpha', 0.2),  # 和子类训练一致
                prob=self.config.get('mixup_prob', 0.8)     # 和子类训练一致
            )
        
        pbar = tqdm(self.train_loader, desc='Training')
        for batch_idx, (images, targets) in enumerate(pbar):
            images, targets = images.to(self.device), targets.to(self.device)
            
            if mixup is not None:
                # 应用MixUp
                mixed_images, targets_a, targets_b, lam = mixup(images, targets)
                
                # 前向传播
                outputs = self.model(mixed_images)
                
                # 计算混合损失
                loss = lam * self.criterion(outputs['logits'], targets_a) + \
                       (1 - lam) * self.criterion(outputs['logits'], targets_b)
                
                # 对于准确率计算，使用混合权重较大的标签
                targets_for_acc = torch.where(
                    torch.tensor(lam >= 0.5, device=self.device).expand_as(targets_a),
                    targets_a, targets_b
                )
            else:
                # 普通训练
                outputs = self.model(images)
                loss = self.criterion(outputs['logits'], targets)
                targets_for_acc = targets
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            pred = outputs['logits'].argmax(dim=1)
            correct += pred.eq(targets_for_acc).sum().item()
            total += targets.size(0)
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        return total_loss / len(self.train_loader), correct / total
    
    @torch.no_grad()
    def validate(self):
        """验证模型性能"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(self.val_loader, desc='Validating')
        for images, targets in pbar:
            images, targets = images.to(self.device), targets.to(self.device)
            
            # 前向传播
            outputs = self.model(images)
            loss = self.criterion(outputs['logits'], targets)
            
            # 统计
            total_loss += loss.item()
            pred = outputs['logits'].argmax(dim=1)
            correct += pred.eq(targets).sum().item()
            total += targets.size(0)
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        return total_loss / len(self.val_loader), correct / total
    
    @torch.no_grad()
    def test_on_real_test_set(self):
        """在真实测试集上评估性能"""
        print("🧪 在真实测试集上评估性能...")
        
        # 创建测试集
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        
        test_dataset = datasets.CIFAR100(
            root=self.config['data_dir'],
            train=False,
            download=False,
            transform=test_transform
        )
        
        test_superclass_dataset = SuperclassDataset(test_dataset, self.fine_to_coarse)
        test_loader = DataLoader(
            test_superclass_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )
        
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(test_loader, desc='Testing')
        for images, targets in pbar:
            images, targets = images.to(self.device), targets.to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs['logits'], targets)
            
            total_loss += loss.item()
            pred = outputs['logits'].argmax(dim=1)
            correct += pred.eq(targets).sum().item()
            total += targets.size(0)
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        test_loss = total_loss / len(test_loader)
        test_acc = correct / total
        
        print(f"🎯 真实测试集性能: 损失={test_loss:.4f}, 准确率={test_acc*100:.2f}%")
        return test_loss, test_acc
    
    def save_checkpoint(self, epoch, val_acc, test_acc=None):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_acc': val_acc,
            'test_acc': test_acc,
            'history': self.history,
            'config': self.config,
            'fine_to_coarse_mapping': self.fine_to_coarse,
            'coarse_names': self.coarse_names,
            'training_strategy': 'partial_freeze_layer4'
        }
        
        # 保存当前epoch的检查点
        torch.save(checkpoint, self.train_dir / f'checkpoint_epoch_{epoch}.pth')
        
        # 如果是最佳模型，单独保存
        if not self.history['val_acc'] or val_acc > max(self.history['val_acc']):
            torch.save(checkpoint, self.train_dir / 'best_superclass_model.pth')
            # 同时保存到根目录
            torch.save(checkpoint, self.save_dir / 'superclass_head_partial_freeze.pth')
    
    def save_config(self):
        """保存训练配置"""
        config_with_meta = {
            **self.config,
            'timestamp': self.timestamp,
            'device': str(self.device),
            'num_superclasses': len(self.coarse_names),
            'coarse_names': self.coarse_names,
            'training_strategy': 'partial_freeze_layer4',
            'freeze_description': '冻结Conv1+Layer1+Layer2+Layer3，解冻Layer4+分类头'
        }
        
        with open(self.train_dir / 'config.json', 'w') as f:
            json.dump(config_with_meta, f, indent=4)
    
    def plot_training_history(self):
        """绘制训练历史"""
        if not self.history['train_loss']:
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # 损失曲线
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss')
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # 准确率曲线
        ax2.plot(epochs, [acc*100 for acc in self.history['train_acc']], 'b-', label='Training Accuracy')
        ax2.plot(epochs, [acc*100 for acc in self.history['val_acc']], 'r-', label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        # 学习率曲线
        if self.history['learning_rates']:
            backbone_lrs = [lr_pair[0] for lr_pair in self.history['learning_rates']]
            head_lrs = [lr_pair[1] for lr_pair in self.history['learning_rates']]
            ax3.plot(epochs, backbone_lrs, 'g-', label='Backbone LR', alpha=0.7)
            ax3.plot(epochs, head_lrs, 'orange', label='Head LR', alpha=0.7)
            ax3.set_title('Learning Rate Schedule')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Learning Rate')
            ax3.set_yscale('log')
            ax3.legend()
            ax3.grid(True)
        
        # 验证准确率分布
        if len(self.history['val_acc']) > 1:
            ax4.hist(self.history['val_acc'], bins=20, alpha=0.7, color='purple')
            ax4.set_title('Validation Accuracy Distribution')
            ax4.set_xlabel('Accuracy')
            ax4.set_ylabel('Frequency')
            ax4.grid(True)
        
        plt.tight_layout()
        plt.savefig(self.train_dir / f'training_history_partial_freeze_{self.timestamp}.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def train(self):
        """完整训练流程"""
        best_val_acc = 0
        
        print(f"🚀 开始超类分类头训练（部分冻结策略），共 {self.config['epochs']} 个epoch")
        print(f"🧊 冻结策略: 保守部分冻结（只解冻Layer4）")
        print(f"超类数量: {len(self.coarse_names)}")
        print(f"优化器: {self.config.get('optimizer_type', 'sgd')}")
        
        for epoch in range(self.config['epochs']):
            print(f"\nEpoch {epoch+1}/{self.config['epochs']}")
            
            # 训练一个epoch
            train_loss, train_acc = self.train_epoch()
            
            # 验证
            val_loss, val_acc = self.validate()
            
            # 每5个epoch在测试集上评估一次
            test_acc = None
            if (epoch + 1) % 5 == 0:
                _, test_acc = self.test_on_real_test_set()
            
            # 更新历史记录
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # 记录学习率
            current_lrs = [group['lr'] for group in self.optimizer.param_groups]
            self.history['learning_rates'].append(current_lrs)
            
            # 更新TensorBoard
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Validation', val_loss, epoch)
            self.writer.add_scalar('Accuracy/Train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/Validation', val_acc, epoch)
            self.writer.add_scalar('Learning_Rate/Backbone', current_lrs[0], epoch)
            self.writer.add_scalar('Learning_Rate/Head', current_lrs[1], epoch)
            
            if test_acc is not None:
                self.writer.add_scalar('Accuracy/Test', test_acc, epoch)
            
            # 学习率调度
            if self.scheduler:
                self.scheduler.step()
            
            # 保存检查点
            self.save_checkpoint(epoch, val_acc, test_acc)
            
            # 打印结果
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%")
            if test_acc is not None:
                print(f"Test Acc: {test_acc*100:.2f}%")
            print(f"Learning Rates: Backbone={current_lrs[0]:.6f}, Head={current_lrs[1]:.6f}")
            
            # 更新最佳精度
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                print(f"🎉 新的最佳验证准确率: {best_val_acc*100:.2f}%")
            
            # 早停检查
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"早停触发! 验证损失连续 {self.patience} 轮没有改善")
                    self.early_stopping = True
                    break
        
        # 训练结束后在测试集上进行最终评估
        print("\n🏁 训练完成，进行最终测试集评估...")
        final_test_loss, final_test_acc = self.test_on_real_test_set()
        
        # 训练结束
        self.writer.close()
        self.plot_training_history()
        
        # 保存训练日志
        log_path = Path('results') / 'superclass_training_log_partial_freeze.txt'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(log_path, 'w') as f:
            f.write(f"超类分类头训练完成（部分冻结策略）\n")
            f.write(f"训练时间: {self.timestamp}\n")
            f.write(f"冻结策略: 保守部分冻结（只解冻Layer4）\n")
            f.write(f"最佳验证准确率: {best_val_acc*100:.2f}%\n")
            f.write(f"最终测试准确率: {final_test_acc*100:.2f}%\n")
            f.write(f"训练轮数: {len(self.history['val_acc'])}\n")
            f.write(f"早停: {'是' if self.early_stopping else '否'}\n")
            f.write(f"模型保存路径: {self.save_dir / 'superclass_head_partial_freeze.pth'}\n")
        
        print(f"\n✅ 训练完成!")
        print(f"最佳验证准确率: {best_val_acc*100:.2f}%")
        print(f"最终测试准确率: {final_test_acc*100:.2f}%")
        print(f"模型已保存到: {self.save_dir / 'superclass_head_partial_freeze.pth'}")
        print(f"训练日志已保存到: {log_path}")
        
        return best_val_acc, final_test_acc

def main():
    parser = argparse.ArgumentParser(description='训练CIFAR-100超类分类头（部分冻结策略）')
    parser.add_argument('--epochs', type=int, default=40, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=128, help='批量大小')
    parser.add_argument('--lr', type=float, default=0.05, help='分类头学习率（和子类训练一致）')
    parser.add_argument('--backbone_lr', type=float, default=0.005, help='backbone学习率（和子类训练一致）')
    parser.add_argument('--patience', type=int, default=12, help='早停耐心值（和子类训练一致）')
    parser.add_argument('--data_dir', type=str, default='./data', help='数据目录')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='保存目录')
    parser.add_argument('--pretrained_checkpoint', type=str, default='checkpoints/best_checkpoint.pth',
                       help='预训练模型路径')
    
    args = parser.parse_args()
    
    # 训练配置 - 使用子类训练的成功参数
    config = {
        'data_dir': args.data_dir,
        'save_dir': args.save_dir,
        'pretrained_checkpoint': args.pretrained_checkpoint,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,            # 0.05 - 和子类训练一致
        'backbone_lr': args.backbone_lr,     # 0.005 - 和子类训练一致
        'epochs': args.epochs,
        'num_workers': 4,                    # 和子类训练一致
        'optimizer_type': 'sgd',             # 和子类训练一致
        'momentum': 0.9,                     # 和子类训练一致
        'nesterov': True,                    # 和子类训练一致
        'weight_decay': 5e-4,                # 和子类训练一致
        'lr_scheduler': 'cosine',            # 和子类训练一致
        'min_lr': 1e-6,                     # 恢复到最佳表现的参数
        'dropout_rate': 0.4,                 # 和子类训练一致
        'label_smoothing': 0.1,              # 和子类训练一致 (从0.05改为0.1)
        'use_cutout': True,                  # 和子类训练一致
        'use_mixup': True,                   # 和子类训练一致
        'mixup_alpha': 0.2,                  # 恢复到最佳表现的参数
        'mixup_prob': 0.8,                   # 恢复到最佳表现的参数
        'early_stopping_patience': args.patience
    }
    
    print("🔥 使用部分冻结策略训练超类分类头")
    print("策略详情:")
    print("  - 冻结: Conv1 + Layer1 + Layer2 + Layer3")
    print("  - 解冻: Layer4 + 超类分类头")
    print(f"  - Backbone学习率: {args.backbone_lr}")
    print(f"  - 分类头学习率: {args.lr}")
    print("  - 预期效果: 在效率和性能之间取得平衡")
    
    # 创建训练器并开始训练
    trainer = SuperclassTrainerPartialFreeze(config)
    best_val_acc, final_test_acc = trainer.train()
    
    print(f"\n🎉 部分冻结策略训练完成!")
    print(f"最佳验证准确率: {best_val_acc*100:.2f}%")
    print(f"最终测试准确率: {final_test_acc*100:.2f}%")

if __name__ == '__main__':
    main() 