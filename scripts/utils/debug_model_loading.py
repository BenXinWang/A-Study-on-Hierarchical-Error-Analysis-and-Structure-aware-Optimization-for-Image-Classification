#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
from models import ModifiedResNet50

def test_baseline_model():
    """测试基线模型加载和预测"""
    print("=" * 50)
    print("测试基线模型")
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
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    test_dataset = datasets.CIFAR100(root='./data', train=False, download=True, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)
    
    # 测试前几个batch
    correct = 0
    total = 0
    
    with torch.no_grad():
        for i, (images, targets) in enumerate(test_loader):
            if i >= 3:  # 只测试前3个batch
                break
                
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
            
            print(f"Batch {i+1}: 准确率 = {(predicted == targets).float().mean().item():.4f}")
    
    accuracy = 100 * correct / total
    print(f"基线模型测试准确率: {accuracy:.2f}%")
    return accuracy

def test_intelligent_model():
    """测试智能分层模型加载和预测"""
    print("=" * 50)
    print("测试智能分层模型")
    print("=" * 50)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else 
                         "cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载子类模型
    checkpoint = torch.load("checkpoints/best_checkpoint.pth", map_location='cpu')
    model = ModifiedResNet50(mode='subclass_only', dropout_rate=0.4)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # 创建测试数据加载器
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    test_dataset = datasets.CIFAR100(root='./data', train=False, download=True, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)
    
    # 测试前几个batch
    correct = 0
    total = 0
    
    with torch.no_grad():
        for i, (images, targets) in enumerate(test_loader):
            if i >= 3:  # 只测试前3个batch
                break
                
            images = images.to(device)
            targets = targets.to(device)
            
            # 使用与智能分层分类器相同的方式
            features = model.features(images)
            features = features.view(features.size(0), -1)
            features = model.dropout(features)
            logits = model.subclass_head(features)
            
            _, predicted = torch.max(logits, 1)
            
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            
            print(f"Batch {i+1}: 准确率 = {(predicted == targets).float().mean().item():.4f}")
    
    accuracy = 100 * correct / total
    print(f"智能分层模型测试准确率: {accuracy:.2f}%")
    return accuracy

def main():
    print("调试模型加载问题")
    print("=" * 60)
    
    # 测试基线模型
    baseline_acc = test_baseline_model()
    
    print("\n" + "=" * 60)
    
    # 测试智能分层模型
    intelligent_acc = test_intelligent_model()
    
    print("\n" + "=" * 60)
    print("对比结果:")
    print(f"基线模型准确率: {baseline_acc:.2f}%")
    print(f"智能分层模型准确率: {intelligent_acc:.2f}%")
    print(f"差异: {intelligent_acc - baseline_acc:+.2f}%")
    
    if abs(intelligent_acc - baseline_acc) < 1.0:
        print("✅ 模型加载正确，性能差异在可接受范围内")
    else:
        print("❌ 模型加载存在问题，性能差异过大")

if __name__ == "__main__":
    main() 