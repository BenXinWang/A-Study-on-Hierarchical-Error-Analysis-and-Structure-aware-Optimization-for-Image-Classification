#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import pickle
from typing import Dict, Tuple, List
import os

# 导入现有模块
from models import ModifiedResNet50

class HierarchicalClassifier(nn.Module):
    """
    分层分类器 - 结合子类和超类分类头的置信度决策系统
    """
    
    def __init__(self, subclass_checkpoint_path: str, superclass_checkpoint_path: str):
        """
        初始化分层分类器
        
        Args:
            subclass_checkpoint_path: 子类分类器检查点路径
            superclass_checkpoint_path: 超类分类器检查点路径
        """
        super().__init__()
        
        # 设备设置
        self.device = torch.device("mps" if torch.backends.mps.is_available() else 
                                 "cuda" if torch.cuda.is_available() else "cpu")
        
        # 加载子类模型
        self._load_subclass_model(subclass_checkpoint_path)
        
        # 加载超类模型
        self._load_superclass_model(superclass_checkpoint_path)
        
        # 加载类别映射
        self._load_class_mappings()
        
        print(f"分层分类器初始化完成，使用设备: {self.device}")
        print(f"子类数量: 100, 超类数量: {len(self.coarse_names)}")
    
    def _load_subclass_model(self, checkpoint_path: str):
        """加载子类分类模型"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"子类模型检查点不存在: {checkpoint_path}")
        
        print(f"加载子类模型: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # 创建子类模型
        self.subclass_model = ModifiedResNet50(mode='subclass_only', dropout_rate=0.4)
        self.subclass_model.load_state_dict(checkpoint['model_state_dict'])
        self.subclass_model.to(self.device)
        self.subclass_model.eval()
        
        # 提取backbone和子类分类头
        self.backbone = self.subclass_model.features
        self.subclass_head = self.subclass_model.subclass_head
        
        print(f"子类模型加载完成，验证准确率: {checkpoint.get('val_acc', 'N/A')}")
    
    def _load_superclass_model(self, checkpoint_path: str):
        """加载超类分类模型"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"超类模型检查点不存在: {checkpoint_path}")
        
        print(f"加载超类模型: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # 创建超类模型
        superclass_model = ModifiedResNet50(mode='superclass_only', dropout_rate=0.4)
        superclass_model.load_state_dict(checkpoint['model_state_dict'])
        superclass_model.to(self.device)
        superclass_model.eval()
        
        # 提取超类分类头
        self.superclass_head = superclass_model.superclass_head
        
        # 保存超类相关信息
        self.fine_to_coarse = checkpoint.get('fine_to_coarse_mapping', {})
        self.coarse_names = checkpoint.get('coarse_names', [])
        
        print(f"超类模型加载完成，验证准确率: {checkpoint.get('val_acc', 'N/A')}")
    
    def _load_class_mappings(self):
        """加载类别映射信息"""
        # 如果超类模型中没有映射信息，从CIFAR-100数据集加载
        if not self.fine_to_coarse or not self.coarse_names:
            try:
                meta_file = '../../data/cifar-100-python/meta'
                with open(meta_file, 'rb') as f:
                    meta = pickle.load(f)
                    fine_names = meta['fine_label_names']
                    self.coarse_names = meta['coarse_label_names']
                
                train_file = '../../data/cifar-100-python/train'
                with open(train_file, 'rb') as f:
                    train_data = pickle.load(f, encoding='bytes')
                    fine_labels = train_data[b'fine_labels']
                    coarse_labels = train_data[b'coarse_labels']
                
                # 创建映射
                self.fine_to_coarse = {}
                for fine_idx, coarse_idx in zip(fine_labels, coarse_labels):
                    if fine_idx not in self.fine_to_coarse:
                        self.fine_to_coarse[fine_idx] = coarse_idx
                
                print("从CIFAR-100数据集加载类别映射")
                
            except Exception as e:
                print(f"警告：无法加载类别映射: {e}")
                self.fine_to_coarse = {}
                self.coarse_names = []
        
        # 创建超类到子类的反向映射
        self.coarse_to_fine = {}
        for fine_idx, coarse_idx in self.fine_to_coarse.items():
            if coarse_idx not in self.coarse_to_fine:
                self.coarse_to_fine[coarse_idx] = []
            self.coarse_to_fine[coarse_idx].append(fine_idx)
    
    def calculate_confidences(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算子类和超类的预测置信度
        
        Args:
            features: 输入特征 [batch_size, 2048]
            
        Returns:
            sub_confidence: 子类预测置信度 [batch_size]
            super_confidence: 超类预测置信度 [batch_size]
        """
        # 子类预测
        sub_logits = self.subclass_head(features)
        sub_probs = F.softmax(sub_logits, dim=1)
        sub_confidence = sub_probs.max(dim=1)[0]
        
        # 超类预测
        super_logits = self.superclass_head(features)
        super_probs = F.softmax(super_logits, dim=1)
        super_confidence = super_probs.max(dim=1)[0]
        
        return sub_confidence, super_confidence
    
    def hierarchical_predict(self, x: torch.Tensor, threshold: float = 0.8) -> Dict[str, torch.Tensor]:
        """
        分层预测函数 - 核心决策机制
        
        Args:
            x: 输入图像 [batch_size, 3, 32, 32]
            threshold: 置信度阈值
            
        Returns:
            包含预测结果的字典：
            - features: 提取的特征
            - sub_logits: 子类预测logits
            - super_logits: 超类预测logits
            - sub_probs: 子类预测概率
            - super_probs: 超类预测概率
            - sub_confidence: 子类预测置信度
            - super_confidence: 超类预测置信度
            - use_subclass: 是否使用子类预测的布尔掩码
            - final_predictions: 最终预测结果
            - decision_confidence: 决策置信度
        """
        # 特征提取
        features = self.backbone(x)
        features = features.view(features.size(0), -1)  # [batch_size, 2048]
        
        # 子类预测
        sub_logits = self.subclass_head(features)
        sub_probs = F.softmax(sub_logits, dim=1)
        sub_confidence = sub_probs.max(dim=1)[0]
        sub_predictions = sub_probs.argmax(dim=1)
        
        # 超类预测
        super_logits = self.superclass_head(features)
        super_probs = F.softmax(super_logits, dim=1)
        super_confidence = super_probs.max(dim=1)[0]
        super_predictions = super_probs.argmax(dim=1)
        
        # 决策机制：基于子类置信度
        use_subclass = sub_confidence > threshold
        
        # 生成最终预测
        final_predictions = torch.where(use_subclass, sub_predictions, 
                                      self._map_superclass_to_subclass(super_predictions))
        
        # 计算决策置信度
        decision_confidence = torch.where(use_subclass, sub_confidence, super_confidence)
        
        return {
            'features': features,
            'sub_logits': sub_logits,
            'super_logits': super_logits,
            'sub_probs': sub_probs,
            'super_probs': super_probs,
            'sub_confidence': sub_confidence,
            'super_confidence': super_confidence,
            'use_subclass': use_subclass,
            'final_predictions': final_predictions,
            'decision_confidence': decision_confidence,
            'sub_predictions': sub_predictions,
            'super_predictions': super_predictions
        }
    
    def _map_superclass_to_subclass(self, super_predictions: torch.Tensor) -> torch.Tensor:
        """
        将超类预测映射到子类预测
        
        Args:
            super_predictions: 超类预测 [batch_size]
            
        Returns:
            mapped_predictions: 映射后的子类预测 [batch_size]
        """
        batch_size = super_predictions.size(0)
        mapped_predictions = torch.zeros_like(super_predictions)
        
        for i in range(batch_size):
            super_idx = super_predictions[i].item()
            # 从该超类中随机选择一个子类（或选择第一个）
            if super_idx in self.coarse_to_fine:
                # 这里简单选择第一个子类，实际应用中可以有更复杂的策略
                mapped_predictions[i] = self.coarse_to_fine[super_idx][0]
            else:
                # 如果映射不存在，保持原预测
                mapped_predictions[i] = super_predictions[i]
        
        return mapped_predictions
    
    def forward(self, x: torch.Tensor, threshold: float = 0.8) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入图像
            threshold: 置信度阈值
            
        Returns:
            预测结果字典
        """
        return self.hierarchical_predict(x, threshold)
    
    def evaluate_threshold(self, dataloader, thresholds: List[float]) -> Dict[float, Dict[str, float]]:
        """
        评估不同阈值的性能
        
        Args:
            dataloader: 测试数据加载器
            thresholds: 要测试的阈值列表
            
        Returns:
            每个阈值的性能指标
        """
        self.eval()
        results = {}
        
        # 收集所有预测结果
        all_targets = []
        all_sub_predictions = []
        all_super_predictions = []
        all_sub_confidences = []
        all_super_confidences = []
        
        print("收集预测结果...")
        with torch.no_grad():
            for images, targets in dataloader:
                images = images.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.hierarchical_predict(images, threshold=0.0)  # 使用最低阈值收集所有信息
                
                all_targets.append(targets.cpu())
                all_sub_predictions.append(outputs['sub_predictions'].cpu())
                all_super_predictions.append(outputs['super_predictions'].cpu())
                all_sub_confidences.append(outputs['sub_confidence'].cpu())
                all_super_confidences.append(outputs['super_confidence'].cpu())
        
        # 合并所有结果
        all_targets = torch.cat(all_targets)
        all_sub_predictions = torch.cat(all_sub_predictions)
        all_super_predictions = torch.cat(all_super_predictions)
        all_sub_confidences = torch.cat(all_sub_confidences)
        all_super_confidences = torch.cat(all_super_confidences)
        
        print(f"评估 {len(thresholds)} 个阈值...")
        
        # 评估每个阈值
        for threshold in thresholds:
            # 应用当前阈值的决策
            use_subclass = all_sub_confidences > threshold
            
            # 生成最终预测
            final_predictions = torch.where(use_subclass, all_sub_predictions,
                                          self._map_superclass_to_subclass_batch(all_super_predictions))
            
            # 计算准确率
            accuracy = (final_predictions == all_targets).float().mean().item()
            
            # 计算严重错误率（跨超类错误）
            severe_error_rate = self._calculate_severe_error_rate(
                all_targets.numpy(), final_predictions.numpy()
            )
            
            # 计算决策分布
            subclass_usage = use_subclass.float().mean().item()
            
            # 计算平均置信度
            decision_confidences = torch.where(use_subclass, all_sub_confidences, all_super_confidences)
            avg_confidence = decision_confidences.mean().item()
            
            results[threshold] = {
                'accuracy': accuracy,
                'severe_error_rate': severe_error_rate,
                'subclass_usage': subclass_usage,
                'superclass_usage': 1 - subclass_usage,
                'avg_confidence': avg_confidence
            }
            
            print(f"阈值 {threshold:.2f}: 准确率 {accuracy:.4f}, 严重错误率 {severe_error_rate:.4f}, "
                  f"子类使用率 {subclass_usage:.4f}")
        
        return results
    
    def _map_superclass_to_subclass_batch(self, super_predictions: torch.Tensor) -> torch.Tensor:
        """批量版本的超类到子类映射"""
        mapped_predictions = torch.zeros_like(super_predictions)
        
        for super_idx, fine_indices in self.coarse_to_fine.items():
            mask = super_predictions == super_idx
            if mask.any():
                # 选择第一个子类
                mapped_predictions[mask] = fine_indices[0]
        
        return mapped_predictions
    
    def _calculate_severe_error_rate(self, true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
        """
        计算严重错误率（跨超类错误）
        
        Args:
            true_labels: 真实标签
            pred_labels: 预测标签
            
        Returns:
            严重错误率
        """
        if len(self.fine_to_coarse) == 0:
            return 0.0
        
        total_errors = 0
        severe_errors = 0
        
        for true_label, pred_label in zip(true_labels, pred_labels):
            if true_label != pred_label:
                total_errors += 1
                # 检查是否为跨超类错误
                true_super = self.fine_to_coarse.get(true_label, -1)
                pred_super = self.fine_to_coarse.get(pred_label, -1)
                
                if true_super != pred_super:
                    severe_errors += 1
        
        return severe_errors / len(true_labels) if len(true_labels) > 0 else 0.0
    
    def get_confidence_statistics(self, dataloader) -> Dict[str, float]:
        """
        获取置信度统计信息
        
        Args:
            dataloader: 数据加载器
            
        Returns:
            置信度统计信息
        """
        self.eval()
        
        all_sub_confidences = []
        all_super_confidences = []
        
        with torch.no_grad():
            for images, _ in dataloader:
                images = images.to(self.device)
                
                outputs = self.hierarchical_predict(images, threshold=0.0)
                
                all_sub_confidences.append(outputs['sub_confidence'].cpu())
                all_super_confidences.append(outputs['super_confidence'].cpu())
        
        all_sub_confidences = torch.cat(all_sub_confidences)
        all_super_confidences = torch.cat(all_super_confidences)
        
        return {
            'sub_mean': all_sub_confidences.mean().item(),
            'sub_std': all_sub_confidences.std().item(),
            'sub_min': all_sub_confidences.min().item(),
            'sub_max': all_sub_confidences.max().item(),
            'super_mean': all_super_confidences.mean().item(),
            'super_std': all_super_confidences.std().item(),
            'super_min': all_super_confidences.min().item(),
            'super_max': all_super_confidences.max().item()
        }
    
    def save_model(self, save_path: str):
        """
        保存完整的分层分类系统
        
        Args:
            save_path: 保存路径
        """
        checkpoint = {
            'backbone_state_dict': self.backbone.state_dict(),
            'subclass_head_state_dict': self.subclass_head.state_dict(),
            'superclass_head_state_dict': self.superclass_head.state_dict(),
            'fine_to_coarse_mapping': self.fine_to_coarse,
            'coarse_to_fine_mapping': self.coarse_to_fine,
            'coarse_names': self.coarse_names,
            'model_type': 'HierarchicalClassifier'
        }
        
        torch.save(checkpoint, save_path)
        print(f"分层分类系统已保存到: {save_path}")
    
    @classmethod
    def load_model(cls, save_path: str):
        """
        加载保存的分层分类系统
        
        Args:
            save_path: 模型保存路径
            
        Returns:
            加载的分层分类器实例
        """
        checkpoint = torch.load(save_path, map_location='cpu')
        
        # 这里需要重新实现加载逻辑，因为我们需要原始的检查点路径
        # 暂时抛出异常，提示使用原始构造函数
        raise NotImplementedError("请使用原始的子类和超类检查点路径创建分层分类器")

def create_hierarchical_classifier(subclass_checkpoint: str = "checkpoints/best_checkpoint.pth",
                                 superclass_checkpoint: str = "checkpoints/superclass_head.pth") -> HierarchicalClassifier:
    """
    创建分层分类器的便捷函数
    
    Args:
        subclass_checkpoint: 子类模型检查点路径
        superclass_checkpoint: 超类模型检查点路径
        
    Returns:
        分层分类器实例
    """
    return HierarchicalClassifier(subclass_checkpoint, superclass_checkpoint)

if __name__ == "__main__":
    # 测试分层分类器
    try:
        classifier = create_hierarchical_classifier()
        print("分层分类器创建成功!")
        
        # 测试前向传播
        dummy_input = torch.randn(2, 3, 32, 32).to(classifier.device)
        with torch.no_grad():
            outputs = classifier(dummy_input, threshold=0.8)
            print(f"测试输入形状: {dummy_input.shape}")
            print(f"最终预测: {outputs['final_predictions']}")
            print(f"子类置信度: {outputs['sub_confidence']}")
            print(f"超类置信度: {outputs['super_confidence']}")
            print(f"使用子类预测: {outputs['use_subclass']}")
        
    except Exception as e:
        print(f"测试失败: {e}")
        print("请确保子类和超类模型检查点存在") 