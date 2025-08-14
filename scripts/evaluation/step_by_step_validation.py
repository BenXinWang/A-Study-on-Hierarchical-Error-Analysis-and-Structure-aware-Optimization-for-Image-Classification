#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import numpy as np
import pickle
from datetime import datetime
import os

# 导入相关模块
from models import ModifiedResNet50
from intelligent_hierarchical_classifier import create_intelligent_hierarchical_classifier

def create_test_loader(batch_size=128):
    """创建测试数据加载器"""
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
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

def load_class_mappings():
    """加载CIFAR-100类别映射"""
    try:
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
    except Exception as e:
        print(f"加载类别映射失败: {e}")
        return {}, [], []

def step1_test_subclass_baseline():
    """步骤1：测试子类基线模型的性能"""
    print("=" * 60)
    print("步骤1：测试子类基线模型")
    print("=" * 60)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else 
                         "cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载基线模型
    print("加载子类基线模型...")
    checkpoint = torch.load("checkpoints/best_checkpoint.pth", map_location='cpu')
    model = ModifiedResNet50(mode='subclass_only', dropout_rate=0.4)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"检查点信息:")
    print(f"  训练轮数: {checkpoint.get('epoch', 'N/A')}")
    print(f"  保存时验证准确率: {checkpoint.get('val_acc', 'N/A')}")
    
    # 测试性能
    test_loader = create_test_loader()
    correct = 0
    total = 0
    
    print("开始测试...")
    with torch.no_grad():
        for i, (images, targets) in enumerate(test_loader):
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            
            _, predicted = torch.max(logits, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            
            if i % 20 == 0:
                print(f"  处理批次 {i+1}/{len(test_loader)}")
    
    accuracy = 100 * correct / total
    print(f"子类基线模型测试集准确率: {accuracy:.2f}%")
    return accuracy

def step2_test_superclass_head():
    """步骤2：测试超类分类头的性能"""
    print("=" * 60)
    print("步骤2：测试超类分类头")
    print("=" * 60)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else 
                         "cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载超类模型
    print("加载超类模型...")
    if not os.path.exists("checkpoints/superclass_head.pth"):
        print("❌ 超类模型检查点不存在！")
        return 0.0
    
    checkpoint = torch.load("checkpoints/superclass_head.pth", map_location='cpu')
    model = ModifiedResNet50(mode='superclass_only', dropout_rate=0.4)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"检查点信息:")
    print(f"  训练轮数: {checkpoint.get('epoch', 'N/A')}")
    print(f"  保存时验证准确率: {checkpoint.get('val_acc', 'N/A')}")
    
    # 加载类别映射
    fine_to_coarse, coarse_names, fine_names = load_class_mappings()
    if not fine_to_coarse:
        print("❌ 无法加载类别映射！")
        return 0.0
    
    # 测试性能
    test_loader = create_test_loader()
    correct = 0
    total = 0
    
    print("开始测试...")
    with torch.no_grad():
        for i, (images, targets) in enumerate(test_loader):
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            
            _, predicted = torch.max(logits, 1)
            
            # 将子类标签转换为超类标签进行比较
            for j in range(targets.size(0)):
                true_super = fine_to_coarse.get(targets[j].item(), -1)
                pred_super = predicted[j].item()
                
                if true_super == pred_super:
                    correct += 1
                total += 1
            
            if i % 20 == 0:
                print(f"  处理批次 {i+1}/{len(test_loader)}")
    
    accuracy = 100 * correct / total
    print(f"超类分类头测试集准确率: {accuracy:.2f}%")
    return accuracy

def step3_test_feature_consistency():
    """步骤3：测试特征提取的一致性"""
    print("=" * 60)
    print("步骤3：测试特征提取一致性")
    print("=" * 60)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else 
                         "cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载两个模型
    sub_checkpoint = torch.load("checkpoints/best_checkpoint.pth", map_location='cpu')
    sub_model = ModifiedResNet50(mode='subclass_only', dropout_rate=0.4)
    sub_model.load_state_dict(sub_checkpoint['model_state_dict'])
    sub_model.to(device)
    sub_model.eval()
    
    super_checkpoint = torch.load("checkpoints/superclass_head.pth", map_location='cpu')
    super_model = ModifiedResNet50(mode='superclass_only', dropout_rate=0.4)
    super_model.load_state_dict(super_checkpoint['model_state_dict'])
    super_model.to(device)
    super_model.eval()
    
    # 测试特征一致性
    test_loader = create_test_loader(batch_size=32)  # 小批次用于测试
    
    feature_differences = []
    
    with torch.no_grad():
        for i, (images, targets) in enumerate(test_loader):
            if i >= 5:  # 只测试前5个批次
                break
                
            images = images.to(device)
            
            # 提取特征
            sub_outputs = sub_model(images)
            super_outputs = super_model(images)
            
            sub_features = sub_outputs['features']
            super_features = super_outputs['features']
            
            # 计算特征差异
            diff = torch.abs(sub_features - super_features).mean().item()
            feature_differences.append(diff)
            
            print(f"  批次 {i+1}: 特征差异 = {diff:.6f}")
    
    avg_diff = np.mean(feature_differences)
    print(f"平均特征差异: {avg_diff:.6f}")
    
    if avg_diff < 1e-5:
        print("✅ 特征提取一致性良好")
        return True
    else:
        print("❌ 特征提取存在差异，可能影响性能")
        return False

def step4_test_confidence_distribution():
    """步骤4：测试置信度分布"""
    print("=" * 60)
    print("步骤4：测试置信度分布")
    print("=" * 60)
    
    # 创建智能分层分类器
    classifier = create_intelligent_hierarchical_classifier()
    test_loader = create_test_loader(batch_size=128)
    
    all_sub_confidences = []
    all_super_confidences = []
    all_sub_predictions = []
    all_super_predictions = []
    all_targets = []
    
    print("收集置信度数据...")
    with torch.no_grad():
        for i, (images, targets) in enumerate(test_loader):
            if i >= 10:  # 测试前10个批次
                break
                
            images = images.to(classifier.device)
            targets = targets.to(classifier.device)
            
            outputs = classifier.intelligent_hierarchical_predict(images, threshold=0.0)
            
            all_sub_confidences.append(outputs['sub_confidence'].cpu())
            all_super_confidences.append(outputs['super_confidence'].cpu())
            all_sub_predictions.append(outputs['sub_predictions'].cpu())
            all_super_predictions.append(outputs['super_predictions'].cpu())
            all_targets.append(targets.cpu())
    
    # 合并数据
    all_sub_confidences = torch.cat(all_sub_confidences)
    all_super_confidences = torch.cat(all_super_confidences)
    all_sub_predictions = torch.cat(all_sub_predictions)
    all_super_predictions = torch.cat(all_super_predictions)
    all_targets = torch.cat(all_targets)
    
    # 分析置信度分布
    print(f"子类置信度统计:")
    print(f"  均值: {all_sub_confidences.mean().item():.4f}")
    print(f"  标准差: {all_sub_confidences.std().item():.4f}")
    print(f"  最小值: {all_sub_confidences.min().item():.4f}")
    print(f"  最大值: {all_sub_confidences.max().item():.4f}")
    
    print(f"超类置信度统计:")
    print(f"  均值: {all_super_confidences.mean().item():.4f}")
    print(f"  标准差: {all_super_confidences.std().item():.4f}")
    print(f"  最小值: {all_super_confidences.min().item():.4f}")
    print(f"  最大值: {all_super_confidences.max().item():.4f}")
    
    # 测试子类准确率
    sub_correct = (all_sub_predictions == all_targets).sum().item()
    sub_accuracy = sub_correct / len(all_targets)
    print(f"子类预测准确率: {sub_accuracy:.4f}")
    
    # 测试超类准确率
    super_correct = 0
    for i in range(len(all_targets)):
        true_super = classifier.fine_to_coarse.get(all_targets[i].item(), -1)
        pred_super = all_super_predictions[i].item()
        if true_super == pred_super:
            super_correct += 1
    
    super_accuracy = super_correct / len(all_targets)
    print(f"超类预测准确率: {super_accuracy:.4f}")
    
    return {
        'sub_confidence_mean': all_sub_confidences.mean().item(),
        'super_confidence_mean': all_super_confidences.mean().item(),
        'sub_accuracy': sub_accuracy,
        'super_accuracy': super_accuracy
    }

def step5_test_hierarchical_logic():
    """步骤5：测试分层决策逻辑"""
    print("=" * 60)
    print("步骤5：测试分层决策逻辑")
    print("=" * 60)
    
    classifier = create_intelligent_hierarchical_classifier()
    test_loader = create_test_loader(batch_size=32)
    
    # 测试不同阈值下的行为
    thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
    
    # 收集一批数据
    images, targets = next(iter(test_loader))
    images = images.to(classifier.device)
    targets = targets.to(classifier.device)
    
    print("测试不同阈值下的决策行为:")
    print(f"{'阈值':<6} {'子类使用率':<10} {'平均置信度':<10} {'子类准确率':<10} {'超类准确率':<10}")
    print("-" * 60)
    
    for threshold in thresholds:
        with torch.no_grad():
            outputs = classifier.intelligent_hierarchical_predict(images, threshold=threshold)
            
            use_subclass = outputs['use_subclass']
            sub_predictions = outputs['sub_predictions']
            super_predictions = outputs['super_predictions']
            
            # 计算使用率
            subclass_usage = use_subclass.float().mean().item()
            
            # 计算平均置信度
            decision_confidence = torch.where(use_subclass, outputs['sub_confidence'], outputs['super_confidence'])
            avg_confidence = decision_confidence.mean().item()
            
            # 计算子类准确率
            sub_correct = (sub_predictions == targets).float().mean().item()
            
            # 计算超类准确率
            super_correct = 0
            for i in range(len(targets)):
                true_super = classifier.fine_to_coarse.get(targets[i].item(), -1)
                pred_super = super_predictions[i].item()
                if true_super == pred_super:
                    super_correct += 1
            super_acc = super_correct / len(targets)
            
            print(f"{threshold:<6.1f} {subclass_usage:<10.4f} {avg_confidence:<10.4f} {sub_correct:<10.4f} {super_acc:<10.4f}")
    
    print("✅ 分层决策逻辑测试完成")

def step6_diagnose_performance_gap():
    """步骤6：诊断性能差距"""
    print("=" * 60)
    print("步骤6：诊断性能差距")
    print("=" * 60)
    
    # 获取各组件性能
    sub_baseline = step1_test_subclass_baseline()
    super_acc = step2_test_superclass_head()
    feature_consistent = step3_test_feature_consistency()
    confidence_stats = step4_test_confidence_distribution()
    
    print("=" * 60)
    print("性能差距诊断报告")
    print("=" * 60)
    
    print(f"1. 子类基线准确率: {sub_baseline:.2f}%")
    print(f"2. 超类分类准确率: {super_acc:.2f}%")
    print(f"3. 特征提取一致性: {'良好' if feature_consistent else '存在问题'}")
    print(f"4. 智能系统中子类准确率: {confidence_stats['sub_accuracy']*100:.2f}%")
    print(f"5. 智能系统中超类准确率: {confidence_stats['super_accuracy']*100:.2f}%")
    
    # 分析问题
    problems = []
    
    if confidence_stats['sub_accuracy'] * 100 < sub_baseline - 5:
        problems.append("智能系统中子类性能显著下降")
    
    if confidence_stats['super_accuracy'] * 100 < super_acc - 5:
        problems.append("智能系统中超类性能显著下降")
    
    if not feature_consistent:
        problems.append("特征提取不一致")
    
    if confidence_stats['sub_confidence_mean'] < 0.5:
        problems.append("子类置信度过低")
    
    if confidence_stats['super_confidence_mean'] < 0.5:
        problems.append("超类置信度过低")
    
    print("\n潜在问题:")
    if problems:
        for i, problem in enumerate(problems, 1):
            print(f"  {i}. {problem}")
    else:
        print("  未发现明显问题")
    
    # 给出建议
    print("\n建议:")
    if confidence_stats['sub_accuracy'] * 100 < sub_baseline - 5:
        print("  - 检查智能分层分类器中的子类预测逻辑")
        print("  - 验证模型加载和推理过程")
    
    if not feature_consistent:
        print("  - 检查模型权重加载是否正确")
        print("  - 确认backbone参数是否一致")
    
    if len(problems) == 0:
        print("  - 系统各组件工作正常，可能需要调整阈值策略")
        print("  - 考虑改进分层决策机制")

def main():
    print("CIFAR-100 智能分层分类系统逐步验证")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    try:
        # 逐步验证每个组件
        step1_test_subclass_baseline()
        print()
        
        step2_test_superclass_head()
        print()
        
        step3_test_feature_consistency()
        print()
        
        step4_test_confidence_distribution()
        print()
        
        step5_test_hierarchical_logic()
        print()
        
        step6_diagnose_performance_gap()
        
    except Exception as e:
        print(f"验证过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 