#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.utils.data as data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import argparse
import json
from typing import Dict, List, Tuple
from scipy import stats
from tqdm import tqdm

# 导入现有模块
from models import ModifiedResNet50
from hierarchical_classifier import HierarchicalClassifier, create_hierarchical_classifier
from error_analyzer import analyze_errors  # 复用现有的错误分析功能

class SystemEvaluator:
    """
    分层分类系统评估器 - 对比基线和分层系统性能
    """
    
    def __init__(self, test_loader: data.DataLoader):
        """
        初始化系统评估器
        
        Args:
            test_loader: 测试数据加载器
        """
        self.test_loader = test_loader
        self.device = torch.device("mps" if torch.backends.mps.is_available() else 
                                 "cuda" if torch.cuda.is_available() else "cpu")
        
        # 加载基线模型
        self.baseline_model = self._load_baseline_model()
        
        # 加载分层分类器
        self.hierarchical_classifier = self._load_hierarchical_classifier()
        
        print(f"系统评估器初始化完成，使用设备: {self.device}")
        print(f"测试集大小: {len(test_loader.dataset)}")
    
    def _load_baseline_model(self) -> ModifiedResNet50:
        """加载基线子类分类模型"""
        print("加载基线模型...")
        model = ModifiedResNet50(mode='subclass_only', dropout_rate=0.4)
        checkpoint = torch.load('checkpoints/best_checkpoint.pth', map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        print(f"基线模型加载完成，验证准确率: {checkpoint.get('val_acc', 'N/A')}")
        return model
    
    def _load_hierarchical_classifier(self) -> HierarchicalClassifier:
        """加载分层分类器"""
        print("加载分层分类器...")
        classifier = create_hierarchical_classifier(
            'checkpoints/best_checkpoint.pth',
            'checkpoints/superclass_head.pth'
        )
        return classifier
    
    @torch.no_grad()
    def evaluate_baseline(self) -> Dict[str, float]:
        """
        评估基线模型性能
        
        Returns:
            基线模型性能指标
        """
        print("评估基线模型...")
        self.baseline_model.eval()
        
        all_predictions = []
        all_targets = []
        all_confidences = []
        
        for images, targets in tqdm(self.test_loader, desc="基线模型评估"):
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            # 前向传播
            outputs = self.baseline_model(images)
            logits = outputs['logits']
            probs = torch.softmax(logits, dim=1)
            
            # 收集结果
            predictions = probs.argmax(dim=1)
            confidences = probs.max(dim=1)[0]
            
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())
            all_confidences.append(confidences.cpu())
        
        # 合并结果
        all_predictions = torch.cat(all_predictions)
        all_targets = torch.cat(all_targets)
        all_confidences = torch.cat(all_confidences)
        
        # 计算指标
        accuracy = (all_predictions == all_targets).float().mean().item()
        
        # 计算严重错误率
        severe_error_rate = self._calculate_severe_error_rate(
            all_targets.numpy(), all_predictions.numpy()
        )
        
        # 计算置信度统计
        avg_confidence = all_confidences.mean().item()
        confidence_std = all_confidences.std().item()
        
        baseline_metrics = {
            'accuracy': accuracy,
            'severe_error_rate': severe_error_rate,
            'avg_confidence': avg_confidence,
            'confidence_std': confidence_std,
            'predictions': all_predictions.numpy(),
            'targets': all_targets.numpy(),
            'confidences': all_confidences.numpy()
        }
        
        print(f"基线模型性能:")
        print(f"  准确率: {accuracy:.4f}")
        print(f"  严重错误率: {severe_error_rate:.4f}")
        print(f"  平均置信度: {avg_confidence:.4f}")
        
        return baseline_metrics
    
    @torch.no_grad()
    def evaluate_hierarchical(self, threshold: float) -> Dict[str, float]:
        """
        评估分层分类系统性能
        
        Args:
            threshold: 置信度阈值
            
        Returns:
            分层系统性能指标
        """
        print(f"评估分层分类系统 (阈值={threshold})...")
        self.hierarchical_classifier.eval()
        
        all_final_predictions = []
        all_targets = []
        all_sub_predictions = []
        all_super_predictions = []
        all_sub_confidences = []
        all_super_confidences = []
        all_decision_confidences = []
        all_use_subclass = []
        
        for images, targets in tqdm(self.test_loader, desc="分层系统评估"):
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            # 分层预测
            outputs = self.hierarchical_classifier(images, threshold=threshold)
            
            # 收集结果
            all_final_predictions.append(outputs['final_predictions'].cpu())
            all_targets.append(targets.cpu())
            all_sub_predictions.append(outputs['sub_predictions'].cpu())
            all_super_predictions.append(outputs['super_predictions'].cpu())
            all_sub_confidences.append(outputs['sub_confidence'].cpu())
            all_super_confidences.append(outputs['super_confidence'].cpu())
            all_decision_confidences.append(outputs['decision_confidence'].cpu())
            all_use_subclass.append(outputs['use_subclass'].cpu())
        
        # 合并结果
        all_final_predictions = torch.cat(all_final_predictions)
        all_targets = torch.cat(all_targets)
        all_sub_predictions = torch.cat(all_sub_predictions)
        all_super_predictions = torch.cat(all_super_predictions)
        all_sub_confidences = torch.cat(all_sub_confidences)
        all_super_confidences = torch.cat(all_super_confidences)
        all_decision_confidences = torch.cat(all_decision_confidences)
        all_use_subclass = torch.cat(all_use_subclass)
        
        # 计算指标
        accuracy = (all_final_predictions == all_targets).float().mean().item()
        
        # 计算严重错误率
        severe_error_rate = self._calculate_severe_error_rate(
            all_targets.numpy(), all_final_predictions.numpy()
        )
        
        # 计算决策统计
        subclass_usage = all_use_subclass.float().mean().item()
        avg_decision_confidence = all_decision_confidences.mean().item()
        
        # 分别计算子类和超类的准确率
        sub_mask = all_use_subclass
        super_mask = ~all_use_subclass
        
        sub_accuracy = 0.0
        super_accuracy = 0.0
        
        if sub_mask.sum() > 0:
            sub_correct = (all_sub_predictions[sub_mask] == all_targets[sub_mask]).float()
            sub_accuracy = sub_correct.mean().item()
        
        if super_mask.sum() > 0:
            super_correct = (all_final_predictions[super_mask] == all_targets[super_mask]).float()
            super_accuracy = super_correct.mean().item()
        
        hierarchical_metrics = {
            'accuracy': accuracy,
            'severe_error_rate': severe_error_rate,
            'subclass_usage': subclass_usage,
            'superclass_usage': 1 - subclass_usage,
            'avg_decision_confidence': avg_decision_confidence,
            'sub_accuracy': sub_accuracy,
            'super_accuracy': super_accuracy,
            'threshold': threshold,
            'predictions': all_final_predictions.numpy(),
            'targets': all_targets.numpy(),
            'sub_predictions': all_sub_predictions.numpy(),
            'super_predictions': all_super_predictions.numpy(),
            'use_subclass': all_use_subclass.numpy()
        }
        
        print(f"分层系统性能:")
        print(f"  准确率: {accuracy:.4f}")
        print(f"  严重错误率: {severe_error_rate:.4f}")
        print(f"  子类使用率: {subclass_usage:.4f}")
        print(f"  子类准确率: {sub_accuracy:.4f}")
        print(f"  超类准确率: {super_accuracy:.4f}")
        
        return hierarchical_metrics
    
    def _calculate_severe_error_rate(self, true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
        """
        计算严重错误率（跨超类错误）
        
        Args:
            true_labels: 真实标签
            pred_labels: 预测标签
            
        Returns:
            严重错误率
        """
        # 使用分层分类器中的映射
        fine_to_coarse = self.hierarchical_classifier.fine_to_coarse
        
        if len(fine_to_coarse) == 0:
            return 0.0
        
        total_errors = 0
        severe_errors = 0
        
        for true_label, pred_label in zip(true_labels, pred_labels):
            if true_label != pred_label:
                total_errors += 1
                # 检查是否为跨超类错误
                true_super = fine_to_coarse.get(true_label, -1)
                pred_super = fine_to_coarse.get(pred_label, -1)
                
                if true_super != pred_super:
                    severe_errors += 1
        
        return severe_errors / len(true_labels) if len(true_labels) > 0 else 0.0
    
    def compare_systems(self, baseline_metrics: Dict, hierarchical_metrics: Dict) -> Dict:
        """
        对比两个系统的性能
        
        Args:
            baseline_metrics: 基线系统指标
            hierarchical_metrics: 分层系统指标
            
        Returns:
            对比结果
        """
        print("\\n对比系统性能...")
        
        # 计算改善程度
        accuracy_improvement = hierarchical_metrics['accuracy'] - baseline_metrics['accuracy']
        severe_error_improvement = baseline_metrics['severe_error_rate'] - hierarchical_metrics['severe_error_rate']
        
        # 计算相对改善
        accuracy_rel_improvement = (accuracy_improvement / baseline_metrics['accuracy']) * 100
        severe_error_rel_improvement = (severe_error_improvement / baseline_metrics['severe_error_rate']) * 100 if baseline_metrics['severe_error_rate'] > 0 else 0
        
        # 统计显著性检验
        # 使用McNemar检验比较两个分类器的性能
        baseline_correct = (baseline_metrics['predictions'] == baseline_metrics['targets'])
        hierarchical_correct = (hierarchical_metrics['predictions'] == hierarchical_metrics['targets'])
        
        # 创建2x2列联表
        both_correct = np.sum(baseline_correct & hierarchical_correct)
        baseline_only = np.sum(baseline_correct & ~hierarchical_correct)
        hierarchical_only = np.sum(~baseline_correct & hierarchical_correct)
        both_wrong = np.sum(~baseline_correct & ~hierarchical_correct)
        
        # McNemar检验
        if baseline_only + hierarchical_only > 0:
            mcnemar_stat = (abs(baseline_only - hierarchical_only) - 1) ** 2 / (baseline_only + hierarchical_only)
            p_value = 1 - stats.chi2.cdf(mcnemar_stat, 1)
        else:
            mcnemar_stat = 0
            p_value = 1.0
        
        comparison_results = {
            'baseline_accuracy': baseline_metrics['accuracy'],
            'hierarchical_accuracy': hierarchical_metrics['accuracy'],
            'accuracy_improvement': accuracy_improvement,
            'accuracy_rel_improvement': accuracy_rel_improvement,
            'baseline_severe_error_rate': baseline_metrics['severe_error_rate'],
            'hierarchical_severe_error_rate': hierarchical_metrics['severe_error_rate'],
            'severe_error_improvement': severe_error_improvement,
            'severe_error_rel_improvement': severe_error_rel_improvement,
            'mcnemar_statistic': mcnemar_stat,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'confusion_matrix': {
                'both_correct': both_correct,
                'baseline_only': baseline_only,
                'hierarchical_only': hierarchical_only,
                'both_wrong': both_wrong
            },
            'threshold': hierarchical_metrics['threshold'],
            'subclass_usage': hierarchical_metrics['subclass_usage']
        }
        
        # 打印对比结果
        print(f"性能对比结果:")
        print(f"{'='*50}")
        print(f"准确率:")
        print(f"  基线: {baseline_metrics['accuracy']:.4f}")
        print(f"  分层: {hierarchical_metrics['accuracy']:.4f}")
        print(f"  改善: {accuracy_improvement:+.4f} ({accuracy_rel_improvement:+.2f}%)")
        print(f"")
        print(f"严重错误率:")
        print(f"  基线: {baseline_metrics['severe_error_rate']:.4f}")
        print(f"  分层: {hierarchical_metrics['severe_error_rate']:.4f}")
        print(f"  改善: {severe_error_improvement:+.4f} ({severe_error_rel_improvement:+.2f}%)")
        print(f"")
        print(f"统计显著性:")
        print(f"  McNemar统计量: {mcnemar_stat:.4f}")
        print(f"  p值: {p_value:.6f}")
        print(f"  显著性 (p<0.05): {'是' if comparison_results['significant'] else '否'}")
        print(f"")
        print(f"决策分布:")
        print(f"  子类使用率: {hierarchical_metrics['subclass_usage']:.4f}")
        print(f"  最优阈值: {hierarchical_metrics['threshold']}")
        
        return comparison_results
    
    def analyze_error_patterns(self, baseline_metrics: Dict, hierarchical_metrics: Dict, save_dir: str = 'results'):
        """
        分析错误模式的变化
        
        Args:
            baseline_metrics: 基线系统指标
            hierarchical_metrics: 分层系统指标
            save_dir: 保存目录
        """
        print("\\n分析错误模式...")
        
        # 基线错误分析
        baseline_errors = baseline_metrics['predictions'] != baseline_metrics['targets']
        baseline_error_indices = np.where(baseline_errors)[0]
        
        # 分层系统错误分析
        hierarchical_errors = hierarchical_metrics['predictions'] != hierarchical_metrics['targets']
        hierarchical_error_indices = np.where(hierarchical_errors)[0]
        
        # 错误变化分析
        fixed_errors = set(baseline_error_indices) - set(hierarchical_error_indices)  # 基线错误但分层正确
        new_errors = set(hierarchical_error_indices) - set(baseline_error_indices)    # 基线正确但分层错误
        persistent_errors = set(baseline_error_indices) & set(hierarchical_error_indices)  # 两者都错误
        
        error_analysis = {
            'total_samples': len(baseline_metrics['targets']),
            'baseline_errors': len(baseline_error_indices),
            'hierarchical_errors': len(hierarchical_error_indices),
            'fixed_errors': len(fixed_errors),
            'new_errors': len(new_errors),
            'persistent_errors': len(persistent_errors),
            'error_reduction': len(baseline_error_indices) - len(hierarchical_error_indices)
        }
        
        print(f"错误模式分析:")
        print(f"  总样本数: {error_analysis['total_samples']}")
        print(f"  基线错误数: {error_analysis['baseline_errors']}")
        print(f"  分层错误数: {error_analysis['hierarchical_errors']}")
        print(f"  修复错误数: {error_analysis['fixed_errors']}")
        print(f"  新增错误数: {error_analysis['new_errors']}")
        print(f"  持续错误数: {error_analysis['persistent_errors']}")
        print(f"  净错误减少: {error_analysis['error_reduction']}")
        
        # 保存错误分析结果
        save_dir = Path(save_dir)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        with open(save_dir / f'error_pattern_analysis_{timestamp}.json', 'w') as f:
            # 将numpy类型转换为Python原生类型以便JSON序列化
            serializable_analysis = {}
            for k, v in error_analysis.items():
                if isinstance(v, (np.integer, np.floating)):
                    serializable_analysis[k] = v.item()
                else:
                    serializable_analysis[k] = v
            json.dump(serializable_analysis, f, indent=4)
        
        return error_analysis
    
    def generate_comprehensive_report(self, baseline_metrics: Dict, hierarchical_metrics: Dict, 
                                    comparison_results: Dict, save_dir: str = 'results'):
        """
        生成综合评估报告
        
        Args:
            baseline_metrics: 基线系统指标
            hierarchical_metrics: 分层系统指标
            comparison_results: 对比结果
            save_dir: 保存目录
        """
        print("\\n生成综合评估报告...")
        
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 创建综合报告
        comprehensive_report = {
            'evaluation_timestamp': timestamp,
            'test_dataset_size': len(self.test_loader.dataset),
            'baseline_performance': {
                'accuracy': baseline_metrics['accuracy'],
                'severe_error_rate': baseline_metrics['severe_error_rate'],
                'avg_confidence': baseline_metrics['avg_confidence'],
                'confidence_std': baseline_metrics['confidence_std']
            },
            'hierarchical_performance': {
                'accuracy': hierarchical_metrics['accuracy'],
                'severe_error_rate': hierarchical_metrics['severe_error_rate'],
                'subclass_usage': hierarchical_metrics['subclass_usage'],
                'superclass_usage': hierarchical_metrics['superclass_usage'],
                'sub_accuracy': hierarchical_metrics['sub_accuracy'],
                'super_accuracy': hierarchical_metrics['super_accuracy'],
                'avg_decision_confidence': hierarchical_metrics['avg_decision_confidence'],
                'optimal_threshold': hierarchical_metrics['threshold']
            },
            'performance_improvement': {
                'accuracy_absolute': comparison_results['accuracy_improvement'],
                'accuracy_relative_percent': comparison_results['accuracy_rel_improvement'],
                'severe_error_absolute': comparison_results['severe_error_improvement'],
                'severe_error_relative_percent': comparison_results['severe_error_rel_improvement']
            },
            'statistical_significance': {
                'mcnemar_statistic': comparison_results['mcnemar_statistic'],
                'p_value': comparison_results['p_value'],
                'is_significant': comparison_results['significant']
            },
            'goal_achievement': {
                'severe_error_reduction_target': 0.1,  # 10%
                'severe_error_reduction_achieved': float(comparison_results['severe_error_rel_improvement'] / 100),
                'severe_error_goal_met': bool(comparison_results['severe_error_rel_improvement'] >= 10),
                'accuracy_change_target': 0.005,  # ±0.5%
                'accuracy_change_achieved': float(abs(comparison_results['accuracy_improvement'])),
                'accuracy_goal_met': bool(abs(comparison_results['accuracy_improvement']) <= 0.005)
            }
        }
        
        # 保存报告
        report_path = save_dir / 'reports' / f'system_evaluation_report_{timestamp}.json'
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_path, 'w') as f:
            json.dump(comprehensive_report, f, indent=4)
        
        # 生成可视化
        self.plot_system_comparison(baseline_metrics, hierarchical_metrics, comparison_results, save_dir, timestamp)
        
        print(f"综合评估报告已保存到: {report_path}")
        
        # 打印目标达成情况
        print(f"\\n目标达成情况:")
        print(f"{'='*50}")
        severe_reduction = comprehensive_report['goal_achievement']['severe_error_reduction_achieved']
        accuracy_change = comprehensive_report['goal_achievement']['accuracy_change_achieved']
        
        print(f"严重错误率降低:")
        print(f"  目标: ≥10%")
        print(f"  实际: {severe_reduction*100:.2f}%")
        print(f"  达成: {'✓' if comprehensive_report['goal_achievement']['severe_error_goal_met'] else '✗'}")
        
        print(f"\\nTop-1准确率变化:")
        print(f"  目标: ±0.5%")
        print(f"  实际: {accuracy_change:.4f} ({accuracy_change*100:.2f}%)")
        print(f"  达成: {'✓' if comprehensive_report['goal_achievement']['accuracy_goal_met'] else '✗'}")
        
        return comprehensive_report
    
    def plot_system_comparison(self, baseline_metrics: Dict, hierarchical_metrics: Dict,
                             comparison_results: Dict, save_dir: Path, timestamp: str):
        """
        生成系统对比可视化
        
        Args:
            baseline_metrics: 基线指标
            hierarchical_metrics: 分层指标
            comparison_results: 对比结果
            save_dir: 保存目录
            timestamp: 时间戳
        """
        # 创建图形
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 准确率和严重错误率对比
        metrics = ['Accuracy', 'Severe Error Rate']
        baseline_values = [baseline_metrics['accuracy'], baseline_metrics['severe_error_rate']]
        hierarchical_values = [hierarchical_metrics['accuracy'], hierarchical_metrics['severe_error_rate']]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        ax1.bar(x - width/2, baseline_values, width, label='Baseline', alpha=0.8)
        ax1.bar(x + width/2, hierarchical_values, width, label='Hierarchical', alpha=0.8)
        ax1.set_xlabel('Metrics')
        ax1.set_ylabel('Value')
        ax1.set_title('Performance Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 添加数值标注
        for i, (b_val, h_val) in enumerate(zip(baseline_values, hierarchical_values)):
            ax1.text(i - width/2, b_val + 0.01, f'{b_val:.3f}', ha='center', va='bottom')
            ax1.text(i + width/2, h_val + 0.01, f'{h_val:.3f}', ha='center', va='bottom')
        
        # 2. 改善程度
        improvements = ['Accuracy\\nImprovement', 'Severe Error\\nReduction']
        improvement_values = [
            comparison_results['accuracy_rel_improvement'],
            comparison_results['severe_error_rel_improvement']
        ]
        colors = ['green' if x > 0 else 'red' for x in improvement_values]
        
        bars = ax2.bar(improvements, improvement_values, color=colors, alpha=0.7)
        ax2.set_ylabel('Relative Improvement (%)')
        ax2.set_title('Performance Improvements')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        
        # 添加数值标注
        for bar, val in zip(bars, improvement_values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + (1 if height > 0 else -3),
                    f'{val:+.2f}%', ha='center', va='bottom' if height > 0 else 'top')
        
        # 3. 决策分布
        decision_labels = ['Subclass\\nDecisions', 'Superclass\\nDecisions']
        decision_values = [hierarchical_metrics['subclass_usage'], hierarchical_metrics['superclass_usage']]
        
        ax3.pie(decision_values, labels=decision_labels, autopct='%1.1f%%', startangle=90)
        ax3.set_title(f'Decision Distribution\\n(Threshold = {hierarchical_metrics["threshold"]})')
        
        # 4. 混淆矩阵（系统对比）
        confusion_data = comparison_results['confusion_matrix']
        confusion_matrix = np.array([
            [confusion_data['both_correct'], confusion_data['baseline_only']],
            [confusion_data['hierarchical_only'], confusion_data['both_wrong']]
        ])
        
        im = ax4.imshow(confusion_matrix, cmap='Blues', aspect='auto')
        ax4.set_title('System Comparison Matrix')
        ax4.set_xlabel('Baseline System')
        ax4.set_ylabel('Hierarchical System')
        
        # 设置标签
        ax4.set_xticks([0, 1])
        ax4.set_xticklabels(['Correct', 'Wrong'])
        ax4.set_yticks([0, 1])
        ax4.set_yticklabels(['Correct', 'Wrong'])
        
        # 添加数值标注
        for i in range(2):
            for j in range(2):
                text = ax4.text(j, i, confusion_matrix[i, j], ha="center", va="center", 
                              color="white" if confusion_matrix[i, j] > confusion_matrix.max()/2 else "black")
        
        plt.colorbar(im, ax=ax4)
        
        plt.tight_layout()
        
        # 保存图形
        plot_path = save_dir / 'visualizations' / f'system_comparison_{timestamp}.png'
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"系统对比可视化已保存到: {plot_path}")

def create_test_dataloader(data_dir: str = '../../data', batch_size: int = 128) -> data.DataLoader:
    """
    创建测试数据加载器
    
    Args:
        data_dir: 数据目录
        batch_size: 批量大小
        
    Returns:
        测试数据加载器
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    test_dataset = datasets.CIFAR100(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )
    
    test_loader = data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # 避免multiprocessing问题
        pin_memory=True
    )
    
    return test_loader

def main():
    parser = argparse.ArgumentParser(description='CIFAR-100分层分类系统性能评估')
    parser.add_argument('--data_dir', type=str, default='./data', help='数据目录')
    parser.add_argument('--save_dir', type=str, default='results', help='结果保存目录')
    parser.add_argument('--batch_size', type=int, default=128, help='批量大小')
    parser.add_argument('--threshold', type=float, default=0.8, help='分层系统置信度阈值')
    
    args = parser.parse_args()
    
    try:
        # 创建测试数据加载器
        print("准备测试数据...")
        test_loader = create_test_dataloader(args.data_dir, args.batch_size)
        
        # 创建系统评估器
        evaluator = SystemEvaluator(test_loader)
        
        # 评估基线系统
        baseline_metrics = evaluator.evaluate_baseline()
        
        # 评估分层系统
        hierarchical_metrics = evaluator.evaluate_hierarchical(args.threshold)
        
        # 对比系统性能
        comparison_results = evaluator.compare_systems(baseline_metrics, hierarchical_metrics)
        
        # 分析错误模式
        error_analysis = evaluator.analyze_error_patterns(baseline_metrics, hierarchical_metrics, args.save_dir)
        
        # 生成综合报告
        comprehensive_report = evaluator.generate_comprehensive_report(
            baseline_metrics, hierarchical_metrics, comparison_results, args.save_dir
        )
        
        print("\\n系统评估完成!")
        
    except Exception as e:
        print(f"系统评估失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 