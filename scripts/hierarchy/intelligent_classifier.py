#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import pickle
from typing import Dict, Tuple, List, Optional
import os

# 导入现有模块
from models.resnet import ModifiedResNet50

class IntelligentHierarchicalClassifier(nn.Module):
    """
    智能分层分类器 - 支持真正的分层预测，不强制映射超类到子类
    
    核心理念：
    - 高置信度时：返回子类预测
    - 低置信度时：返回超类预测，承认不确定性
    - 评估指标：分层准确率（完全正确 + 部分正确）
    """
    
    def __init__(self, subclass_checkpoint_path: str, superclass_checkpoint_path: str):
        """
        初始化智能分层分类器
        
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
        
        print(f"智能分层分类器初始化完成，使用设备: {self.device}")
        print(f"子类数量: 100, 超类数量: {len(self.coarse_names)}")
        print("核心特性：智能分层预测，不强制映射超类到子类")
    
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
        
        # 提取backbone、dropout和子类分类头
        self.backbone = self.subclass_model.features
        self.dropout = self.subclass_model.dropout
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
        
        # 提取超类分类头和dropout
        self.superclass_dropout = superclass_model.dropout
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
                meta_file = './data/cifar-100-python/meta'
                with open(meta_file, 'rb') as f:
                    meta = pickle.load(f)
                    fine_names = meta['fine_label_names']
                    self.coarse_names = meta['coarse_label_names']
                
                train_file = './data/cifar-100-python/train'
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
        
        # 创建超类到子类的反向映射（用于分析，不用于强制映射）
        self.coarse_to_fine = {}
        for fine_idx, coarse_idx in self.fine_to_coarse.items():
            if coarse_idx not in self.coarse_to_fine:
                self.coarse_to_fine[coarse_idx] = []
            self.coarse_to_fine[coarse_idx].append(fine_idx)
    
    def intelligent_hierarchical_predict(self, x: torch.Tensor, threshold: float = 0.8) -> Dict[str, torch.Tensor]:
        """
        智能分层预测函数 - 核心创新：不强制映射超类到子类
        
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
            - sub_predictions: 子类预测结果
            - super_predictions: 超类预测结果
            - decision_confidence: 决策置信度
        """
        # 特征提取
        features = self.backbone(x)
        features = features.view(features.size(0), -1)  # [batch_size, 2048]
        # 应用dropout（与基线模型保持一致）
        features = self.dropout(features)
        
        # 子类预测
        sub_logits = self.subclass_head(features)
        sub_probs = F.softmax(sub_logits, dim=1)
        sub_confidence = sub_probs.max(dim=1)[0]
        sub_predictions = sub_probs.argmax(dim=1)
        
        # 超类预测（使用超类的dropout）
        super_features = self.superclass_dropout(features)
        super_logits = self.superclass_head(super_features)
        super_probs = F.softmax(super_logits, dim=1)
        super_confidence = super_probs.max(dim=1)[0]
        super_predictions = super_probs.argmax(dim=1)
        
        # 智能决策机制：基于子类置信度
        use_subclass = sub_confidence > threshold
        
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
            'sub_predictions': sub_predictions,
            'super_predictions': super_predictions,
            'decision_confidence': decision_confidence
        }
    
    def evaluate_hierarchical(self, predictions: Dict[str, torch.Tensor], 
                            targets: torch.Tensor) -> Dict[str, float]:
        """
        分层评估：支持完全正确和部分正确
        
        Args:
            predictions: 预测结果字典
            targets: 真实标签 [batch_size]
            
        Returns:
            分层评估指标：
            - exact_accuracy: 完全正确率（子类预测正确）
            - partial_accuracy: 部分正确率（超类预测正确）
            - hierarchical_accuracy: 分层准确率（完全+部分）
            - intelligent_degradation_rate: 智能降级成功率
            - subclass_usage: 子类使用率
            - superclass_usage: 超类使用率
        """
        use_subclass = predictions['use_subclass']
        sub_predictions = predictions['sub_predictions']
        super_predictions = predictions['super_predictions']
        
        batch_size = targets.size(0)
        
        # 计算完全正确（子类预测正确）
        exact_correct = torch.zeros(batch_size, dtype=torch.bool)
        exact_correct[use_subclass] = (sub_predictions[use_subclass] == targets[use_subclass])
        
        # 计算部分正确（超类预测正确，当使用超类时）
        partial_correct = torch.zeros(batch_size, dtype=torch.bool)
        superclass_mask = ~use_subclass
        
        if superclass_mask.sum() > 0:
            for i in range(batch_size):
                if not use_subclass[i]:  # 使用超类预测时
                    true_super = self.fine_to_coarse.get(targets[i].item(), -1)
                    pred_super = super_predictions[i].item()
                    if true_super == pred_super:
                        partial_correct[i] = True
        
        # 计算各种准确率
        exact_accuracy = exact_correct.float().mean().item()
        partial_accuracy = partial_correct.float().mean().item()
        hierarchical_accuracy = (exact_correct | partial_correct).float().mean().item()
        
        # 计算智能降级成功率
        if superclass_mask.sum() > 0:
            intelligent_degradation_rate = partial_correct[superclass_mask].float().mean().item()
        else:
            intelligent_degradation_rate = 0.0
        
        # 计算使用率统计
        subclass_usage = use_subclass.float().mean().item()
        superclass_usage = 1 - subclass_usage
        
        return {
            'exact_accuracy': exact_accuracy,
            'partial_accuracy': partial_accuracy,
            'hierarchical_accuracy': hierarchical_accuracy,
            'intelligent_degradation_rate': intelligent_degradation_rate,
            'subclass_usage': subclass_usage,
            'superclass_usage': superclass_usage
        }
    
    def evaluate_threshold_hierarchical(self, dataloader, thresholds: List[float]) -> Dict[float, Dict[str, float]]:
        """
        评估不同阈值的分层性能
        
        Args:
            dataloader: 测试数据加载器
            thresholds: 要测试的阈值列表
            
        Returns:
            每个阈值的分层性能指标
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
                
                outputs = self.intelligent_hierarchical_predict(images, threshold=0.0)  # 使用最低阈值收集所有信息
                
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
            
            # 构造预测结果字典
            predictions = {
                'use_subclass': use_subclass,
                'sub_predictions': all_sub_predictions,
                'super_predictions': all_super_predictions,
                'sub_confidence': all_sub_confidences,
                'super_confidence': all_super_confidences
            }
            
            # 分层评估
            hierarchical_metrics = self.evaluate_hierarchical(predictions, all_targets)
            
            # 传统准确率（作为参考）- 只计算子类预测的准确率
            traditional_accuracy = (all_sub_predictions == all_targets).float().mean().item()
            
            # 计算平均置信度
            decision_confidences = torch.where(use_subclass, all_sub_confidences, all_super_confidences)
            avg_confidence = decision_confidences.mean().item()
            
            # 合并所有指标
            results[threshold] = {
                **hierarchical_metrics,
                'traditional_accuracy': traditional_accuracy,
                'avg_confidence': avg_confidence
            }
            
            print(f"阈值 {threshold:.2f}: 分层准确率 {hierarchical_metrics['hierarchical_accuracy']:.4f}, "
                  f"智能降级率 {hierarchical_metrics['intelligent_degradation_rate']:.4f}, "
                  f"子类使用率 {hierarchical_metrics['subclass_usage']:.4f}")
        
        return results
    
    def analyze_confidence_calibration(self, dataloader) -> Dict[str, List[Dict]]:
        """
        分析置信度校准情况
        
        Args:
            dataloader: 数据加载器
            
        Returns:
            置信度校准分析结果
        """
        self.eval()
        
        all_sub_confidences = []
        all_super_confidences = []
        all_sub_predictions = []
        all_super_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for images, targets in dataloader:
                images = images.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.intelligent_hierarchical_predict(images, threshold=0.0)
                
                all_sub_confidences.append(outputs['sub_confidence'].cpu())
                all_super_confidences.append(outputs['super_confidence'].cpu())
                all_sub_predictions.append(outputs['sub_predictions'].cpu())
                all_super_predictions.append(outputs['super_predictions'].cpu())
                all_targets.append(targets.cpu())
        
        all_sub_confidences = torch.cat(all_sub_confidences)
        all_super_confidences = torch.cat(all_super_confidences)
        all_sub_predictions = torch.cat(all_sub_predictions)
        all_super_predictions = torch.cat(all_super_predictions)
        all_targets = torch.cat(all_targets)
        
        # 子类置信度校准
        sub_calibration = self._analyze_confidence_bins(
            all_sub_confidences, all_sub_predictions, all_targets, "子类"
        )
        
        # 超类置信度校准
        super_calibration = self._analyze_confidence_bins(
            all_super_confidences, all_super_predictions, all_targets, "超类"
        )
        
        return {
            'subclass_calibration': sub_calibration,
            'superclass_calibration': super_calibration
        }
    
    def _analyze_confidence_bins(self, confidences: torch.Tensor, predictions: torch.Tensor, 
                               targets: torch.Tensor, prediction_type: str) -> List[Dict]:
        """分析置信度区间的校准情况"""
        confidence_bins = np.linspace(0, 1, 11)
        calibration_results = []
        
        for i in range(len(confidence_bins) - 1):
            bin_mask = (confidences >= confidence_bins[i]) & (confidences < confidence_bins[i+1])
            if bin_mask.sum() > 0:
                if prediction_type == "子类":
                    bin_accuracy = (predictions[bin_mask] == targets[bin_mask]).float().mean().item()
                else:  # 超类
                    bin_accuracy = 0.0
                    correct_count = 0
                    total_count = bin_mask.sum().item()
                    
                    for j in range(len(targets)):
                        if bin_mask[j]:
                            true_super = self.fine_to_coarse.get(targets[j].item(), -1)
                            pred_super = predictions[j].item()
                            if true_super == pred_super:
                                correct_count += 1
                    
                    bin_accuracy = correct_count / total_count if total_count > 0 else 0.0
                
                bin_confidence = confidences[bin_mask].mean().item()
                calibration_results.append({
                    'bin_range': f"{confidence_bins[i]:.1f}-{confidence_bins[i+1]:.1f}",
                    'avg_confidence': bin_confidence,
                    'actual_accuracy': bin_accuracy,
                    'sample_count': bin_mask.sum().item(),
                    'calibration_error': abs(bin_confidence - bin_accuracy)
                })
        
        return calibration_results
    
    def forward(self, x: torch.Tensor, threshold: float = 0.8) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入图像
            threshold: 置信度阈值
            
        Returns:
            智能分层预测结果字典
        """
        return self.intelligent_hierarchical_predict(x, threshold)
    
    def save_model(self, save_path: str):
        """
        保存完整的智能分层分类系统
        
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
            'model_type': 'IntelligentHierarchicalClassifier'
        }
        
        torch.save(checkpoint, save_path)
        print(f"智能分层分类系统已保存到: {save_path}")


def create_intelligent_hierarchical_classifier(
    subclass_checkpoint: str = "checkpoints/best_checkpoint.pth",
    superclass_checkpoint: str = "checkpoints/superclass_partial_freeze_20250720_130450/checkpoint_epoch_9.pth"
) -> IntelligentHierarchicalClassifier:
    """
    创建智能分层分类器的便捷函数
    
    Args:
        subclass_checkpoint: 子类模型检查点路径
        superclass_checkpoint: 超类模型检查点路径
        
    Returns:
        智能分层分类器实例
    """
    return IntelligentHierarchicalClassifier(subclass_checkpoint, superclass_checkpoint)


if __name__ == "__main__":
    # 测试智能分层分类器
    try:
        classifier = create_intelligent_hierarchical_classifier()
        print("智能分层分类器创建成功!")
        
        # 测试前向传播
        dummy_input = torch.randn(2, 3, 32, 32).to(classifier.device)
        with torch.no_grad():
            outputs = classifier(dummy_input, threshold=0.8)
            print(f"测试输入形状: {dummy_input.shape}")
            print(f"子类预测: {outputs['sub_predictions']}")
            print(f"超类预测: {outputs['super_predictions']}")
            print(f"子类置信度: {outputs['sub_confidence']}")
            print(f"超类置信度: {outputs['super_confidence']}")
            print(f"使用子类预测: {outputs['use_subclass']}")
            print("注意：不再强制映射超类到子类！")
        
    except Exception as e:
        print(f"测试失败: {e}")
        print("请确保子类和超类模型检查点存在") 