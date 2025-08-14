#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import numpy as np
import pickle
from collections import Counter

from models import ModifiedResNet50

def load_class_mappings():
    """加载CIFAR-100类别映射"""
    meta_file = './data/cifar-100-python/meta'
    with open(meta_file, 'rb') as f:
        meta = pickle.load(f)
        fine_names = meta['fine_label_names']
        coarse_names = meta['coarse_label_names']
    
    train_file = './data/cifar-100-python/train'
    with open(train_file, 'rb') as f:
        train_data = pickle.load(f, encoding='bytes')
        fine_labels = train_data[b'fine_labels']
        coarse_labels = train_data[b'coarse_labels']
    
    # 创建映射
    fine_to_coarse = {}
    for fine_idx, coarse_idx in zip(fine_labels, coarse_labels):
        if fine_idx not in fine_to_coarse:
            fine_to_coarse[fine_idx] = coarse_idx
    
    return fine_to_coarse, coarse_names, fine_names

def debug_superclass_predictions():
    """调试超类预测问题"""
    print("=" * 60)
    print("调试超类分类头预测问题")
    print("=" * 60)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else 
                         "cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载超类模型
    checkpoint = torch.load("checkpoints/superclass_head.pth", map_location='cpu')
    model = ModifiedResNet50(mode='superclass_only', dropout_rate=0.4)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # 加载类别映射
    fine_to_coarse, coarse_names, fine_names = load_class_mappings()
    
    print(f"超类名称: {coarse_names}")
    print(f"超类数量: {len(coarse_names)}")
    
    # 创建测试数据
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    test_dataset = datasets.CIFAR100(root='./data', train=False, download=True, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)
    
    # 收集预测结果
    all_predictions = []
    all_true_super = []
    all_logits = []
    
    print("收集预测数据...")
    with torch.no_grad():
        for i, (images, targets) in enumerate(test_loader):
            if i >= 10:  # 只测试前10个批次
                break
                
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            logits = outputs['logits']
            _, predicted = torch.max(logits, 1)
            
            # 转换为超类标签
            true_super_batch = []
            for target in targets:
                true_super = fine_to_coarse.get(target.item(), -1)
                true_super_batch.append(true_super)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_true_super.extend(true_super_batch)
            all_logits.append(logits.cpu())
    
    all_logits = torch.cat(all_logits, dim=0)
    
    # 分析预测分布
    pred_counter = Counter(all_predictions)
    true_counter = Counter(all_true_super)
    
    print("\\n预测分布分析:")
    print(f"预测类别分布: {dict(pred_counter)}")
    print(f"真实类别分布: {dict(true_counter)}")
    
    # 分析logits分布
    print(f"\\nLogits统计:")
    print(f"  均值: {all_logits.mean().item():.4f}")
    print(f"  标准差: {all_logits.std().item():.4f}")
    print(f"  最小值: {all_logits.min().item():.4f}")
    print(f"  最大值: {all_logits.max().item():.4f}")
    
    # 分析每个类别的logits
    print(f"\\n各类别logits均值:")
    for i in range(20):
        class_logits = all_logits[:, i]
        print(f"  类别 {i} ({coarse_names[i]}): {class_logits.mean().item():.4f}")
    
    # 计算准确率
    correct = sum(1 for p, t in zip(all_predictions, all_true_super) if p == t)
    accuracy = correct / len(all_predictions)
    print(f"\\n样本准确率: {accuracy:.4f} ({correct}/{len(all_predictions)})")
    
    # 检查是否存在类别不平衡问题
    print(f"\\n类别平衡检查:")
    print(f"最常预测的类别: {pred_counter.most_common(3)}")
    print(f"最少预测的类别: {pred_counter.most_common()[-3:]}")
    
    # 检查模型是否过度偏向某些类别
    softmax_probs = torch.softmax(all_logits, dim=1)
    avg_probs = softmax_probs.mean(dim=0)
    print(f"\\n各类别平均预测概率:")
    for i, prob in enumerate(avg_probs):
        print(f"  类别 {i} ({coarse_names[i]}): {prob.item():.4f}")
    
    # 检查最高概率类别
    max_prob_class = avg_probs.argmax().item()
    print(f"\\n模型最偏向的类别: {max_prob_class} ({coarse_names[max_prob_class]}) - {avg_probs[max_prob_class].item():.4f}")
    
    return {
        'accuracy': accuracy,
        'predictions': all_predictions,
        'true_labels': all_true_super,
        'logits_stats': {
            'mean': all_logits.mean().item(),
            'std': all_logits.std().item(),
            'min': all_logits.min().item(),
            'max': all_logits.max().item()
        }
    }

def compare_with_training_data():
    """与训练数据进行对比"""
    print("=" * 60)
    print("与训练数据对比分析")
    print("=" * 60)
    
    # 加载训练数据中的超类分布
    train_file = './data/cifar-100-python/train'
    with open(train_file, 'rb') as f:
        train_data = pickle.load(f, encoding='bytes')
        train_coarse_labels = train_data[b'coarse_labels']
    
    # 加载测试数据中的超类分布
    test_file = './data/cifar-100-python/test'
    with open(test_file, 'rb') as f:
        test_data = pickle.load(f, encoding='bytes')
        test_coarse_labels = test_data[b'coarse_labels']
    
    train_counter = Counter(train_coarse_labels)
    test_counter = Counter(test_coarse_labels)
    
    print("训练集超类分布:")
    for i in range(20):
        print(f"  类别 {i}: {train_counter[i]} 样本")
    
    print("\\n测试集超类分布:")
    for i in range(20):
        print(f"  类别 {i}: {test_counter[i]} 样本")
    
    # 检查分布是否一致
    train_probs = np.array([train_counter[i] for i in range(20)]) / sum(train_counter.values())
    test_probs = np.array([test_counter[i] for i in range(20)]) / sum(test_counter.values())
    
    print(f"\\n训练集与测试集分布差异:")
    for i in range(20):
        diff = abs(train_probs[i] - test_probs[i])
        print(f"  类别 {i}: {diff:.4f}")
    
    max_diff = max(abs(train_probs[i] - test_probs[i]) for i in range(20))
    print(f"\\n最大分布差异: {max_diff:.4f}")
    
    if max_diff < 0.01:
        print("✅ 训练集与测试集分布基本一致")
    else:
        print("❌ 训练集与测试集分布存在差异")

def main():
    print("超类分类头问题调试")
    print("=" * 60)
    
    try:
        # 调试超类预测
        results = debug_superclass_predictions()
        print()
        
        # 对比训练测试数据分布
        compare_with_training_data()
        
        print("\\n" + "=" * 60)
        print("调试总结")
        print("=" * 60)
        print(f"超类分类头测试准确率: {results['accuracy']:.4f}")
        print(f"Logits统计: 均值={results['logits_stats']['mean']:.4f}, "
              f"标准差={results['logits_stats']['std']:.4f}")
        
        if results['accuracy'] < 0.1:
            print("\\n❌ 超类分类头性能极差，可能存在以下问题:")
            print("  1. 模型权重加载错误")
            print("  2. 类别映射错误")
            print("  3. 训练过程中的标签错误")
            print("  4. 评估逻辑错误")
        
    except Exception as e:
        print(f"调试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 