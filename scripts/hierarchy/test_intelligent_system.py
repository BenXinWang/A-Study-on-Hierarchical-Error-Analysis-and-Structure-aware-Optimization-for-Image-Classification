#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import numpy as np
from datetime import datetime
import argparse

# 导入智能分层分类器
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from intelligent_classifier import create_intelligent_hierarchical_classifier
from models.resnet import ModifiedResNet50

def create_test_loader(batch_size=128):
    """创建测试数据加载器"""
    # 测试时的数据变换（与训练时保持一致）
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    # 加载CIFAR-100测试集
    test_dataset = datasets.CIFAR100(
        root='./data', 
        train=False, 
        download=True, 
        transform=test_transform
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=2
    )
    
    return test_loader

def evaluate_baseline_model():
    """评估基线子类模型的性能"""
    print("=" * 50)
    print("评估基线子类模型")
    print("=" * 50)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else 
                         "cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载基线模型
    checkpoint = torch.load("checkpoints/best_checkpoint.pth", map_location='cpu')
    model = ModifiedResNet50(mode='subclass_only', dropout_rate=0.4)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # 创建测试数据加载器
    test_loader = create_test_loader()
    
    # 评估性能
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            # 处理模型输出（可能是字典或张量）
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            _, predicted = torch.max(logits, 1)
            
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
    
    accuracy = 100 * correct / total
    print(f"基线模型测试集准确率: {accuracy:.2f}%")
    return accuracy

def evaluate_intelligent_system():
    """评估智能分层系统的性能"""
    print("=" * 50)
    print("评估智能分层系统")
    print("=" * 50)
    
    # 创建智能分层分类器
    classifier = create_intelligent_hierarchical_classifier()
    
    # 创建测试数据加载器
    test_loader = create_test_loader()
    
    # 测试不同阈值的性能
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    print(f"测试阈值: {thresholds}")
    
    results = classifier.evaluate_threshold_hierarchical(test_loader, thresholds)
    
    print("\\n" + "=" * 80)
    print("智能分层系统性能分析")
    print("=" * 80)
    print(f"{'阈值':<6} {'分层准确率':<10} {'传统准确率':<10} {'完全正确':<8} {'部分正确':<8} {'子类使用率':<10} {'智能降级率':<10}")
    print("-" * 80)
    
    best_threshold = None
    best_hierarchical_acc = 0
    best_traditional_acc = 0
    
    for threshold in thresholds:
        metrics = results[threshold]
        
        print(f"{threshold:<6.2f} {metrics['hierarchical_accuracy']:<10.4f} "
              f"{metrics['traditional_accuracy']:<10.4f} {metrics['exact_accuracy']:<8.4f} "
              f"{metrics['partial_accuracy']:<8.4f} {metrics['subclass_usage']:<10.4f} "
              f"{metrics['intelligent_degradation_rate']:<10.4f}")
        
        if metrics['hierarchical_accuracy'] > best_hierarchical_acc:
            best_hierarchical_acc = metrics['hierarchical_accuracy']
            best_threshold = threshold
        
        if metrics['traditional_accuracy'] > best_traditional_acc:
            best_traditional_acc = metrics['traditional_accuracy']
    
    print("-" * 80)
    print(f"最佳分层准确率: {best_hierarchical_acc:.4f} (阈值: {best_threshold})")
    print(f"最佳传统准确率: {best_traditional_acc:.4f}")
    
    return results, best_threshold, best_hierarchical_acc

def test_high_threshold_performance():
    """测试高阈值下的性能（接近纯子类预测）"""
    print("=" * 50)
    print("测试高阈值性能（接近纯子类预测）")
    print("=" * 50)
    
    classifier = create_intelligent_hierarchical_classifier()
    test_loader = create_test_loader()
    
    # 测试阈值0.99（几乎总是使用子类预测）
    high_thresholds = [0.95, 0.99, 0.999]
    results = classifier.evaluate_threshold_hierarchical(test_loader, high_thresholds)
    
    for threshold in high_thresholds:
        metrics = results[threshold]
        print(f"阈值 {threshold}: 传统准确率 {metrics['traditional_accuracy']:.4f}, "
              f"子类使用率 {metrics['subclass_usage']:.4f}")
    
    return results

def compare_with_baseline():
    """与基线进行详细对比"""
    print("\\n" + "=" * 60)
    print("基线对比分析")
    print("=" * 60)
    
    # 评估基线
    baseline_acc = evaluate_baseline_model()
    
    # 评估智能系统
    intelligent_results, best_threshold, best_hierarchical_acc = evaluate_intelligent_system()
    
    # 测试高阈值
    high_threshold_results = test_high_threshold_performance()
    
    print("\\n" + "=" * 60)
    print("最终对比结果")
    print("=" * 60)
    print(f"基线模型准确率: {baseline_acc:.2f}%")
    print(f"智能系统最佳分层准确率: {best_hierarchical_acc*100:.2f}% (阈值: {best_threshold})")
    
    # 检查高阈值下的传统准确率
    high_threshold_acc = high_threshold_results[0.99]['traditional_accuracy'] * 100
    print(f"智能系统高阈值(0.99)传统准确率: {high_threshold_acc:.2f}%")
    
    # 分析差异
    diff_hierarchical = best_hierarchical_acc * 100 - baseline_acc
    diff_high_threshold = high_threshold_acc - baseline_acc
    
    print(f"\\n性能差异分析:")
    print(f"分层准确率 vs 基线: {diff_hierarchical:+.2f}%")
    print(f"高阈值传统准确率 vs 基线: {diff_high_threshold:+.2f}%")
    
    if diff_high_threshold < -1:
        print("\\n⚠️  警告：即使在高阈值下，智能系统的传统准确率仍低于基线！")
        print("这可能表明模型加载或评估逻辑存在问题。")
    elif diff_hierarchical > 0:
        print("\\n✅ 成功：智能分层系统的分层准确率超过了基线！")
    else:
        print("\\n❌ 问题：智能分层系统未能超越基线性能。")
    
    return {
        'baseline_accuracy': baseline_acc,
        'best_hierarchical_accuracy': best_hierarchical_acc * 100,
        'best_threshold': best_threshold,
        'high_threshold_accuracy': high_threshold_acc,
        'hierarchical_improvement': diff_hierarchical,
        'high_threshold_difference': diff_high_threshold
    }

def main():
    parser = argparse.ArgumentParser(description='测试智能分层分类系统')
    parser.add_argument('--mode', type=str, default='full', 
                       choices=['baseline', 'intelligent', 'high_threshold', 'full'],
                       help='测试模式')
    
    args = parser.parse_args()
    
    print(f"智能分层分类系统测试")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"测试模式: {args.mode}")
    
    if args.mode == 'baseline':
        evaluate_baseline_model()
    elif args.mode == 'intelligent':
        evaluate_intelligent_system()
    elif args.mode == 'high_threshold':
        test_high_threshold_performance()
    else:  # full
        results = compare_with_baseline()
        
        # 保存结果
        import json
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_file = f"results/intelligent_system_comparison_{timestamp}.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\\n详细结果已保存到: {results_file}")

if __name__ == "__main__":
    main() 