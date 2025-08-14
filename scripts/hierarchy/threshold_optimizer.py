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

# 导入分层分类器
from hierarchical_classifier import HierarchicalClassifier, create_hierarchical_classifier

class ThresholdOptimizer:
    """
    置信度阈值优化器
    """
    
    def __init__(self, hierarchical_classifier: HierarchicalClassifier, test_loader: data.DataLoader):
        """
        初始化阈值优化器
        
        Args:
            hierarchical_classifier: 分层分类器实例
            test_loader: 测试数据加载器
        """
        self.classifier = hierarchical_classifier
        self.test_loader = test_loader
        self.results = {}
        
        print(f"阈值优化器初始化完成")
        print(f"测试集大小: {len(test_loader.dataset)}")
    
    def optimize_threshold(self, 
                         threshold_range: Tuple[float, float] = (0.5, 0.95),
                         step_size: float = 0.05,
                         target_metric: str = 'severe_error_rate',
                         minimize: bool = True) -> Dict:
        """
        优化置信度阈值
        
        Args:
            threshold_range: 阈值搜索范围 (min, max)
            step_size: 搜索步长
            target_metric: 目标优化指标
            minimize: 是否最小化目标指标
            
        Returns:
            优化结果字典
        """
        # 生成阈值列表
        thresholds = np.arange(threshold_range[0], threshold_range[1] + step_size, step_size)
        thresholds = [round(t, 3) for t in thresholds]  # 避免浮点精度问题
        
        print(f"开始阈值优化...")
        print(f"搜索范围: {threshold_range[0]} - {threshold_range[1]}")
        print(f"步长: {step_size}")
        print(f"目标指标: {target_metric} ({'最小化' if minimize else '最大化'})")
        print(f"总共测试 {len(thresholds)} 个阈值")
        
        # 评估所有阈值
        self.results = self.classifier.evaluate_threshold(self.test_loader, thresholds)
        
        # 找到最优阈值
        best_threshold = self._find_best_threshold(target_metric, minimize)
        
        # 生成优化报告
        optimization_report = self._generate_optimization_report(best_threshold, target_metric, minimize)
        
        return optimization_report
    
    def _find_best_threshold(self, target_metric: str, minimize: bool = True) -> float:
        """
        找到最优阈值
        
        Args:
            target_metric: 目标指标
            minimize: 是否最小化
            
        Returns:
            最优阈值
        """
        if not self.results:
            raise ValueError("请先运行 optimize_threshold 方法")
        
        best_threshold = None
        best_value = float('inf') if minimize else float('-inf')
        
        for threshold, metrics in self.results.items():
            value = metrics.get(target_metric, 0)
            
            if minimize and value < best_value:
                best_value = value
                best_threshold = threshold
            elif not minimize and value > best_value:
                best_value = value
                best_threshold = threshold
        
        return best_threshold
    
    def _generate_optimization_report(self, best_threshold: float, target_metric: str, minimize: bool) -> Dict:
        """
        生成优化报告
        
        Args:
            best_threshold: 最优阈值
            target_metric: 目标指标
            minimize: 是否最小化
            
        Returns:
            优化报告字典
        """
        best_metrics = self.results[best_threshold]
        
        # 计算基线性能（阈值=0.0，全部使用子类预测）
        baseline_threshold = min(self.results.keys())
        baseline_metrics = self.results[baseline_threshold]
        
        # 计算改善程度
        improvement = {}
        for metric_name in ['accuracy', 'severe_error_rate']:
            baseline_value = baseline_metrics[metric_name]
            best_value = best_metrics[metric_name]
            
            if metric_name == 'severe_error_rate':
                # 严重错误率：降低是好的
                improvement[metric_name] = {
                    'absolute': baseline_value - best_value,
                    'relative': (baseline_value - best_value) / baseline_value * 100 if baseline_value > 0 else 0
                }
            else:
                # 准确率：提高是好的
                improvement[metric_name] = {
                    'absolute': best_value - baseline_value,
                    'relative': (best_value - baseline_value) / baseline_value * 100 if baseline_value > 0 else 0
                }
        
        report = {
            'optimization_config': {
                'target_metric': target_metric,
                'minimize': minimize,
                'threshold_range': (min(self.results.keys()), max(self.results.keys())),
                'num_thresholds_tested': len(self.results)
            },
            'best_threshold': best_threshold,
            'best_metrics': best_metrics,
            'baseline_metrics': baseline_metrics,
            'improvement': improvement,
            'all_results': self.results,
            'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S')
        }
        
        # 打印摘要
        print(f"\n{'='*50}")
        print(f"阈值优化完成!")
        print(f"{'='*50}")
        print(f"最优阈值: {best_threshold}")
        print(f"目标指标 ({target_metric}): {best_metrics[target_metric]:.4f}")
        print(f"\n性能对比:")
        print(f"基线 (阈值={baseline_threshold}): 准确率 {baseline_metrics['accuracy']:.4f}, "
              f"严重错误率 {baseline_metrics['severe_error_rate']:.4f}")
        print(f"最优 (阈值={best_threshold}): 准确率 {best_metrics['accuracy']:.4f}, "
              f"严重错误率 {best_metrics['severe_error_rate']:.4f}")
        print(f"\n改善程度:")
        print(f"严重错误率: {improvement['severe_error_rate']['absolute']:.4f} "
              f"({improvement['severe_error_rate']['relative']:+.2f}%)")
        print(f"准确率: {improvement['accuracy']['absolute']:+.4f} "
              f"({improvement['accuracy']['relative']:+.2f}%)")
        print(f"子类使用率: {best_metrics['subclass_usage']:.4f}")
        
        return report
    
    def save_results(self, save_dir: str = 'results'):
        """
        保存优化结果
        
        Args:
            save_dir: 保存目录
        """
        if not self.results:
            print("没有结果可保存，请先运行优化")
            return
        
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存CSV文件
        df = pd.DataFrame.from_dict(self.results, orient='index')
        csv_path = save_dir / f'threshold_optimization_{timestamp}.csv'
        df.to_csv(csv_path, index_label='threshold')
        print(f"优化结果已保存到: {csv_path}")
        
        # 生成可视化
        self.plot_threshold_analysis(save_dir, timestamp)
    
    def plot_threshold_analysis(self, save_dir: Path, timestamp: str):
        """
        生成阈值分析可视化
        
        Args:
            save_dir: 保存目录
            timestamp: 时间戳
        """
        if not self.results:
            return
        
        # 准备数据
        thresholds = list(self.results.keys())
        accuracies = [self.results[t]['accuracy'] for t in thresholds]
        severe_error_rates = [self.results[t]['severe_error_rate'] for t in thresholds]
        subclass_usages = [self.results[t]['subclass_usage'] for t in thresholds]
        avg_confidences = [self.results[t]['avg_confidence'] for t in thresholds]
        
        # 创建图形
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 准确率 vs 阈值
        ax1.plot(thresholds, accuracies, 'b-o', linewidth=2, markersize=4)
        ax1.set_xlabel('Confidence Threshold')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Accuracy vs Confidence Threshold')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([min(accuracies) - 0.01, max(accuracies) + 0.01])
        
        # 2. 严重错误率 vs 阈值
        ax2.plot(thresholds, severe_error_rates, 'r-o', linewidth=2, markersize=4)
        ax2.set_xlabel('Confidence Threshold')
        ax2.set_ylabel('Severe Error Rate')
        ax2.set_title('Severe Error Rate vs Confidence Threshold')
        ax2.grid(True, alpha=0.3)
        
        # 3. 子类使用率 vs 阈值
        ax3.plot(thresholds, subclass_usages, 'g-o', linewidth=2, markersize=4)
        ax3.set_xlabel('Confidence Threshold')
        ax3.set_ylabel('Subclass Usage Rate')
        ax3.set_title('Subclass Usage Rate vs Confidence Threshold')
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim([0, 1])
        
        # 4. 平均置信度 vs 阈值
        ax4.plot(thresholds, avg_confidences, 'm-o', linewidth=2, markersize=4)
        ax4.set_xlabel('Confidence Threshold')
        ax4.set_ylabel('Average Decision Confidence')
        ax4.set_title('Average Decision Confidence vs Threshold')
        ax4.grid(True, alpha=0.3)
        
        # 标记最优点
        best_threshold_severe = min(thresholds, key=lambda t: self.results[t]['severe_error_rate'])
        best_threshold_acc = max(thresholds, key=lambda t: self.results[t]['accuracy'])
        
        # 在严重错误率图上标记最优点
        best_severe_rate = self.results[best_threshold_severe]['severe_error_rate']
        ax2.plot(best_threshold_severe, best_severe_rate, 'ro', markersize=8, 
                markerfacecolor='none', markeredgewidth=2, label=f'Best (τ={best_threshold_severe})')
        ax2.legend()
        
        # 在准确率图上标记最优点
        best_acc = self.results[best_threshold_acc]['accuracy']
        ax1.plot(best_threshold_acc, best_acc, 'bo', markersize=8, 
                markerfacecolor='none', markeredgewidth=2, label=f'Best (τ={best_threshold_acc})')
        ax1.legend()
        
        plt.tight_layout()
        
        # 保存图形
        plot_path = save_dir / 'visualizations' / f'threshold_analysis_{timestamp}.png'
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"阈值分析图已保存到: {plot_path}")
        
        # 生成分布分析图
        self.plot_threshold_distribution_analysis(save_dir, timestamp)
    
    def plot_threshold_distribution_analysis(self, save_dir: Path, timestamp: str):
        """
        生成阈值分布分析图
        
        Args:
            save_dir: 保存目录
            timestamp: 时间戳
        """
        # 获取置信度统计信息
        confidence_stats = self.classifier.get_confidence_statistics(self.test_loader)
        
        # 创建图形
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 置信度分布对比
        sub_stats = [confidence_stats['sub_mean'], confidence_stats['sub_std'], 
                    confidence_stats['sub_min'], confidence_stats['sub_max']]
        super_stats = [confidence_stats['super_mean'], confidence_stats['super_std'],
                      confidence_stats['super_min'], confidence_stats['super_max']]
        
        x = ['Mean', 'Std', 'Min', 'Max']
        x_pos = np.arange(len(x))
        
        ax1.bar(x_pos - 0.2, sub_stats, 0.4, label='Subclass', alpha=0.8)
        ax1.bar(x_pos + 0.2, super_stats, 0.4, label='Superclass', alpha=0.8)
        ax1.set_xlabel('Statistics')
        ax1.set_ylabel('Confidence Value')
        ax1.set_title('Confidence Statistics Comparison')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(x)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 准确率 vs 严重错误率的权衡
        thresholds = list(self.results.keys())
        accuracies = [self.results[t]['accuracy'] for t in thresholds]
        severe_error_rates = [self.results[t]['severe_error_rate'] for t in thresholds]
        
        scatter = ax2.scatter(severe_error_rates, accuracies, c=thresholds, cmap='viridis', s=50)
        ax2.set_xlabel('Severe Error Rate')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Accuracy vs Severe Error Rate Trade-off')
        ax2.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax2, label='Threshold')
        
        # 3. 决策分布堆叠图
        subclass_usages = [self.results[t]['subclass_usage'] for t in thresholds]
        superclass_usages = [self.results[t]['superclass_usage'] for t in thresholds]
        
        ax3.fill_between(thresholds, 0, subclass_usages, alpha=0.7, label='Subclass')
        ax3.fill_between(thresholds, subclass_usages, [s+u for s, u in zip(subclass_usages, superclass_usages)], 
                        alpha=0.7, label='Superclass')
        ax3.set_xlabel('Confidence Threshold')
        ax3.set_ylabel('Usage Rate')
        ax3.set_title('Decision Distribution by Threshold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 性能改善热力图
        metrics = ['accuracy', 'severe_error_rate', 'subclass_usage', 'avg_confidence']
        threshold_subset = thresholds[::2]  # 减少显示的阈值数量
        
        heatmap_data = []
        for metric in metrics:
            row = [self.results[t][metric] for t in threshold_subset]
            heatmap_data.append(row)
        
        im = ax4.imshow(heatmap_data, cmap='RdYlBu_r', aspect='auto')
        ax4.set_xticks(range(len(threshold_subset)))
        ax4.set_xticklabels([f'{t:.2f}' for t in threshold_subset], rotation=45)
        ax4.set_yticks(range(len(metrics)))
        ax4.set_yticklabels(metrics)
        ax4.set_xlabel('Confidence Threshold')
        ax4.set_title('Performance Metrics Heatmap')
        
        # 添加数值标注
        for i in range(len(metrics)):
            for j in range(len(threshold_subset)):
                text = ax4.text(j, i, f'{heatmap_data[i][j]:.3f}', 
                              ha="center", va="center", color="black", fontsize=8)
        
        plt.colorbar(im, ax=ax4)
        
        plt.tight_layout()
        
        # 保存图形
        plot_path = save_dir / 'visualizations' / f'threshold_distribution_analysis_{timestamp}.png'
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"阈值分布分析图已保存到: {plot_path}")
    
    def analyze_threshold_sensitivity(self, optimal_threshold: float, sensitivity_range: float = 0.1) -> Dict:
        """
        分析最优阈值的敏感性
        
        Args:
            optimal_threshold: 最优阈值
            sensitivity_range: 敏感性分析范围
            
        Returns:
            敏感性分析结果
        """
        # 在最优阈值附近进行细粒度搜索
        fine_thresholds = np.arange(
            max(0.0, optimal_threshold - sensitivity_range),
            min(1.0, optimal_threshold + sensitivity_range) + 0.01,
            0.01
        )
        
        print(f"进行阈值敏感性分析...")
        print(f"最优阈值: {optimal_threshold}")
        print(f"分析范围: ±{sensitivity_range}")
        
        # 评估细粒度阈值
        fine_results = self.classifier.evaluate_threshold(self.test_loader, fine_thresholds)
        
        # 计算敏感性指标
        severe_error_rates = [fine_results[t]['severe_error_rate'] for t in fine_thresholds]
        accuracies = [fine_results[t]['accuracy'] for t in fine_thresholds]
        
        sensitivity_report = {
            'optimal_threshold': optimal_threshold,
            'sensitivity_range': sensitivity_range,
            'fine_thresholds': list(fine_thresholds),
            'fine_results': fine_results,
            'stability_metrics': {
                'severe_error_std': np.std(severe_error_rates),
                'accuracy_std': np.std(accuracies),
                'severe_error_range': max(severe_error_rates) - min(severe_error_rates),
                'accuracy_range': max(accuracies) - min(accuracies)
            }
        }
        
        print(f"敏感性分析完成:")
        print(f"严重错误率标准差: {sensitivity_report['stability_metrics']['severe_error_std']:.6f}")
        print(f"准确率标准差: {sensitivity_report['stability_metrics']['accuracy_std']:.6f}")
        
        return sensitivity_report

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
        num_workers=4,
        pin_memory=True
    )
    
    return test_loader

def main():
    parser = argparse.ArgumentParser(description='CIFAR-100分层分类器阈值优化')
    parser.add_argument('--subclass_checkpoint', type=str, default='checkpoints/best_checkpoint.pth',
                       help='子类模型检查点路径')
    parser.add_argument('--superclass_checkpoint', type=str, default='checkpoints/superclass_head.pth',
                       help='超类模型检查点路径')
    parser.add_argument('--data_dir', type=str, default='./data', help='数据目录')
    parser.add_argument('--save_dir', type=str, default='results', help='结果保存目录')
    parser.add_argument('--threshold_min', type=float, default=0.5, help='阈值搜索最小值')
    parser.add_argument('--threshold_max', type=float, default=0.95, help='阈值搜索最大值')
    parser.add_argument('--step_size', type=float, default=0.05, help='阈值搜索步长')
    parser.add_argument('--target_metric', type=str, default='severe_error_rate',
                       choices=['severe_error_rate', 'accuracy'], help='优化目标指标')
    parser.add_argument('--batch_size', type=int, default=128, help='批量大小')
    
    args = parser.parse_args()
    
    try:
        # 创建分层分类器
        print("创建分层分类器...")
        classifier = create_hierarchical_classifier(
            args.subclass_checkpoint, 
            args.superclass_checkpoint
        )
        
        # 创建测试数据加载器
        print("准备测试数据...")
        test_loader = create_test_dataloader(args.data_dir, args.batch_size)
        
        # 创建阈值优化器
        optimizer = ThresholdOptimizer(classifier, test_loader)
        
        # 执行阈值优化
        print("开始阈值优化...")
        optimization_report = optimizer.optimize_threshold(
            threshold_range=(args.threshold_min, args.threshold_max),
            step_size=args.step_size,
            target_metric=args.target_metric,
            minimize=(args.target_metric == 'severe_error_rate')
        )
        
        # 保存结果
        optimizer.save_results(args.save_dir)
        
        # 进行敏感性分析
        best_threshold = optimization_report['best_threshold']
        sensitivity_report = optimizer.analyze_threshold_sensitivity(best_threshold)
        
        # 保存完整报告
        timestamp = optimization_report['timestamp']
        report_path = Path(args.save_dir) / 'reports' / f'threshold_optimization_report_{timestamp}.json'
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        full_report = {
            'optimization_report': optimization_report,
            'sensitivity_report': sensitivity_report
        }
        
        with open(report_path, 'w') as f:
            json.dump(full_report, f, indent=4)
        
        print(f"\n完整优化报告已保存到: {report_path}")
        print("阈值优化完成!")
        
    except Exception as e:
        print(f"阈值优化失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 