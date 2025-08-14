#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import torchvision.datasets as datasets
import torch.nn as nn
import numpy as np
import pickle
from collections import Counter
import matplotlib.pyplot as plt
import os

from models import ModifiedResNet50

class SuperclassDataset:
    """超类数据集包装器 - 用于诊断"""
    def __init__(self, original_dataset, fine_to_coarse_mapping):
        self.dataset = original_dataset
        self.fine_to_coarse = fine_to_coarse_mapping
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        image, fine_label = self.dataset[idx]
        coarse_label = self.fine_to_coarse[fine_label]
        return image, coarse_label, fine_label  # 同时返回原始标签用于调试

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

def diagnose_dataset_consistency():
    """诊断数据集一致性"""
    print("=" * 60)
    print("诊断1：数据集一致性检查")
    print("=" * 60)
    
    fine_to_coarse, coarse_names, fine_names = load_class_mappings()
    
    # 检查映射完整性
    print(f"子类数量: {len(fine_names)}")
    print(f"超类数量: {len(coarse_names)}")
    print(f"映射关系数量: {len(fine_to_coarse)}")
    
    if len(fine_to_coarse) != 100:
        print("❌ 映射关系不完整！")
        return False
    
    # 检查每个超类包含的子类数量
    coarse_to_fine = {}
    for fine_idx, coarse_idx in fine_to_coarse.items():
        if coarse_idx not in coarse_to_fine:
            coarse_to_fine[coarse_idx] = []
        coarse_to_fine[coarse_idx].append(fine_idx)
    
    print("\n各超类包含的子类数量:")
    for coarse_idx in range(20):
        subclasses = coarse_to_fine.get(coarse_idx, [])
        print(f"  超类 {coarse_idx} ({coarse_names[coarse_idx]}): {len(subclasses)} 个子类")
        if len(subclasses) != 5:
            print(f"    ❌ 期望5个子类，实际{len(subclasses)}个")
            return False
    
    print("✅ 数据集映射关系正确")
    return True

def diagnose_data_loading():
    """诊断数据加载过程"""
    print("=" * 60)
    print("诊断2：数据加载过程检查")
    print("=" * 60)
    
    fine_to_coarse, coarse_names, fine_names = load_class_mappings()
    
    # 创建数据集
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    train_dataset = datasets.CIFAR100(root='../../data', train=True, download=False, transform=transform)
    superclass_dataset = SuperclassDataset(train_dataset, fine_to_coarse)
    
    # 检查训练集标签分布
    train_coarse_labels = []
    train_fine_labels = []
    
    print("采样1000个训练样本检查标签转换...")
    for i in range(0, len(superclass_dataset), len(superclass_dataset)//1000):
        if len(train_coarse_labels) >= 1000:
            break
        _, coarse_label, fine_label = superclass_dataset[i]
        train_coarse_labels.append(coarse_label)
        train_fine_labels.append(fine_label)
    
    # 验证转换正确性
    conversion_errors = 0
    for fine_label, coarse_label in zip(train_fine_labels, train_coarse_labels):
        expected_coarse = fine_to_coarse[fine_label]
        if expected_coarse != coarse_label:
            conversion_errors += 1
    
    if conversion_errors > 0:
        print(f"❌ 发现 {conversion_errors} 个标签转换错误！")
        return False
    
    # 检查分布
    train_coarse_counter = Counter(train_coarse_labels)
    print(f"\n训练集超类分布（样本）:")
    for i in range(20):
        count = train_coarse_counter.get(i, 0)
        print(f"  超类 {i}: {count} 样本")
    
    # 检查测试集
    test_coarse_labels = []
    test_fine_labels = []
    
    print("\n采样1000个测试样本检查标签转换...")
    for i in range(0, len(test_superclass), len(test_superclass)//1000):
        if len(test_coarse_labels) >= 1000:
            break
        _, coarse_label, fine_label = test_superclass[i]
        test_coarse_labels.append(coarse_label)
        test_fine_labels.append(fine_label)
    
    # 验证测试集转换正确性
    test_conversion_errors = 0
    for fine_label, coarse_label in zip(test_fine_labels, test_coarse_labels):
        expected_coarse = fine_to_coarse[fine_label]
        if expected_coarse != coarse_label:
            test_conversion_errors += 1
    
    if test_conversion_errors > 0:
        print(f"❌ 测试集发现 {test_conversion_errors} 个标签转换错误！")
        return False
    
    print("✅ 数据加载和标签转换正确")
    return True

def diagnose_loss_function():
    """诊断损失函数"""
    print("=" * 60)
    print("诊断3：损失函数检查")
    print("=" * 60)
    
    # 创建模拟数据测试损失函数
    batch_size = 32
    num_classes = 20
    
    # 创建模拟logits和标签
    logits = torch.randn(batch_size, num_classes)
    targets = torch.randint(0, num_classes, (batch_size,))
    
    # 测试CrossEntropyLoss
    criterion = nn.CrossEntropyLoss()
    loss = criterion(logits, targets)
    
    print(f"模拟损失计算:")
    print(f"  Logits形状: {logits.shape}")
    print(f"  Targets形状: {targets.shape}")
    print(f"  损失值: {loss.item():.4f}")
    
    # 测试预测准确率计算
    pred = logits.argmax(dim=1)
    accuracy = (pred == targets).float().mean().item()
    print(f"  模拟准确率: {accuracy:.4f}")
    
    # 测试极端情况
    # 1. 完全正确的预测
    perfect_logits = torch.zeros(batch_size, num_classes)
    for i, target in enumerate(targets):
        perfect_logits[i, target] = 10.0  # 给正确类别很高的logit
    
    perfect_loss = criterion(perfect_logits, targets)
    perfect_pred = perfect_logits.argmax(dim=1)
    perfect_accuracy = (perfect_pred == targets).float().mean().item()
    
    print(f"\n完美预测测试:")
    print(f"  损失值: {perfect_loss.item():.4f}")
    print(f"  准确率: {perfect_accuracy:.4f}")
    
    # 2. 完全随机的预测
    random_logits = torch.randn(batch_size, num_classes) * 0.1  # 很小的随机值
    random_loss = criterion(random_logits, targets)
    random_pred = random_logits.argmax(dim=1)
    random_accuracy = (random_pred == targets).float().mean().item()
    
    print(f"\n随机预测测试:")
    print(f"  损失值: {random_loss.item():.4f}")
    print(f"  准确率: {random_accuracy:.4f}")
    
    # 验证损失函数行为是否合理
    if perfect_loss > random_loss:
        print("❌ 损失函数行为异常：完美预测的损失比随机预测还高！")
        return False
    
    if perfect_accuracy < 0.9:
        print("❌ 完美预测的准确率应该接近1.0")
        return False
    
    print("✅ 损失函数行为正常")
    return True

def diagnose_model_initialization():
    """诊断模型初始化"""
    print("=" * 60)
    print("诊断4：模型初始化检查")
    print("=" * 60)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    # 创建超类模型
    model = ModifiedResNet50(mode='superclass_only', dropout_rate=0.4)
    
    # 检查模型结构
    print("模型结构检查:")
    print(f"  模式: {model.mode}")
    print(f"  是否有超类分类头: {hasattr(model, 'superclass_head')}")
    
    if hasattr(model, 'superclass_head'):
        print(f"  超类分类头输入维度: {model.superclass_head.in_features}")
        print(f"  超类分类头输出维度: {model.superclass_head.out_features}")
        
        if model.superclass_head.out_features != 20:
            print("❌ 超类分类头输出维度应该是20")
            return False
    else:
        print("❌ 模型缺少超类分类头")
        return False
    
    # 测试前向传播
    model.to(device)
    model.eval()
    
    dummy_input = torch.randn(4, 3, 32, 32).to(device)
    
    try:
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"\n前向传播测试:")
        print(f"  输入形状: {dummy_input.shape}")
        print(f"  输出类型: {type(output)}")
        
        if isinstance(output, dict):
            print(f"  输出键: {list(output.keys())}")
            if 'logits' in output:
                print(f"  Logits形状: {output['logits'].shape}")
                if output['logits'].shape != (4, 20):
                    print("❌ Logits形状不正确")
                    return False
            else:
                print("❌ 输出缺少logits")
                return False
        else:
            print("❌ 输出应该是字典格式")
            return False
        
    except Exception as e:
        print(f"❌ 前向传播失败: {e}")
        return False
    
    # 检查参数初始化
    superclass_head_params = list(model.superclass_head.parameters())
    if len(superclass_head_params) > 0:
        weight = superclass_head_params[0]
        print(f"\n参数初始化检查:")
        print(f"  权重形状: {weight.shape}")
        print(f"  权重均值: {weight.mean().item():.6f}")
        print(f"  权重标准差: {weight.std().item():.6f}")
        
        # 检查是否为零初始化（这会导致训练问题）
        if weight.std().item() < 1e-6:
            print("❌ 权重似乎是零初始化，这会导致训练问题")
            return False
    
    print("✅ 模型初始化正常")
    return True

def diagnose_training_data_flow():
    """诊断训练数据流"""
    print("=" * 60)
    print("诊断5：训练数据流检查")
    print("=" * 60)
    
    fine_to_coarse, coarse_names, fine_names = load_class_mappings()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    # 创建小规模数据集用于测试
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    train_dataset = datasets.CIFAR100(root='../../data', train=True, download=False, transform=transform)
    superclass_dataset = SuperclassDataset(train_dataset, fine_to_coarse)
    
    # 创建小批次数据加载器
    dataloader = DataLoader(superclass_dataset, batch_size=16, shuffle=True)
    
    # 创建模型
    model = ModifiedResNet50(mode='superclass_only', dropout_rate=0.4)
    model.to(device)
    model.train()
    
    # 创建优化器和损失函数
    optimizer = torch.optim.SGD(model.superclass_head.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    
    print("执行几步训练测试...")
    
    initial_loss = None
    final_loss = None
    
    for step, (images, coarse_labels, fine_labels) in enumerate(dataloader):
        if step >= 5:  # 只测试5步
            break
        
        images = images.to(device)
        coarse_labels = coarse_labels.to(device)
        
        # 前向传播
        outputs = model(images)
        loss = criterion(outputs['logits'], coarse_labels)
        
        if step == 0:
            initial_loss = loss.item()
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 计算准确率
        pred = outputs['logits'].argmax(dim=1)
        accuracy = (pred == coarse_labels).float().mean().item()
        
        print(f"  步骤 {step+1}: 损失={loss.item():.4f}, 准确率={accuracy:.4f}")
        
        final_loss = loss.item()
    
    # 检查训练是否有效果
    if initial_loss is not None and final_loss is not None:
        loss_change = initial_loss - final_loss
        print(f"\n损失变化: {initial_loss:.4f} -> {final_loss:.4f} (变化: {loss_change:.4f})")
        
        if abs(loss_change) < 1e-6:
            print("❌ 损失没有变化，可能存在训练问题")
            return False
    
    print("✅ 训练数据流正常")
    return True

def check_saved_model():
    """检查已保存的模型"""
    print("=" * 60)
    print("诊断6：已保存模型检查")
    print("=" * 60)
    
    checkpoint_path = "checkpoints/superclass_head.pth"
    
    if not os.path.exists(checkpoint_path):
        print("❌ 超类模型检查点不存在")
        return False
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        print("检查点信息:")
        print(f"  键: {list(checkpoint.keys())}")
        
        if 'val_acc' in checkpoint:
            print(f"  保存的验证准确率: {checkpoint['val_acc']}")
        
        if 'epoch' in checkpoint:
            print(f"  训练轮数: {checkpoint['epoch']}")
        
        if 'history' in checkpoint:
            history = checkpoint['history']
            if 'val_acc' in history and history['val_acc']:
                val_accs = history['val_acc']
                print(f"  验证准确率历史: 最后5个值: {val_accs[-5:]}")
                print(f"  最佳验证准确率: {max(val_accs):.4f}")
                print(f"  最终验证准确率: {val_accs[-1]:.4f}")
                
                # 检查是否过拟合
                if len(val_accs) > 10:
                    early_acc = np.mean(val_accs[5:10])
                    late_acc = np.mean(val_accs[-5:])
                    print(f"  早期准确率(5-10轮): {early_acc:.4f}")
                    print(f"  后期准确率(最后5轮): {late_acc:.4f}")
                    
                    if early_acc > late_acc + 0.05:
                        print("⚠️  可能存在过拟合：后期准确率明显低于早期")
        
        # 检查模型权重
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            superclass_keys = [k for k in state_dict.keys() if 'superclass_head' in k]
            print(f"  超类分类头参数: {len(superclass_keys)} 个")
            
            if superclass_keys:
                # 检查权重分布
                first_weight_key = superclass_keys[0]
                weight = state_dict[first_weight_key]
                print(f"  权重统计 ({first_weight_key}):")
                print(f"    形状: {weight.shape}")
                print(f"    均值: {weight.mean().item():.6f}")
                print(f"    标准差: {weight.std().item():.6f}")
                print(f"    最小值: {weight.min().item():.6f}")
                print(f"    最大值: {weight.max().item():.6f}")
        
    except Exception as e:
        print(f"❌ 加载检查点失败: {e}")
        return False
    
    print("✅ 已保存模型检查完成")
    return True

def main():
    print("超类分类头训练诊断")
    print("=" * 60)
    
    all_tests_passed = True
    
    # 执行所有诊断
    tests = [
        ("数据集一致性", diagnose_dataset_consistency),
        ("数据加载过程", diagnose_data_loading),
        ("损失函数", diagnose_loss_function),
        ("模型初始化", diagnose_model_initialization),
        ("训练数据流", diagnose_training_data_flow),
        ("已保存模型", check_saved_model)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print()
        try:
            result = test_func()
            results[test_name] = result
            if not result:
                all_tests_passed = False
        except Exception as e:
            print(f"❌ {test_name}测试失败: {e}")
            results[test_name] = False
            all_tests_passed = False
    
    print()
    print("=" * 60)
    print("诊断总结")
    print("=" * 60)
    
    for test_name, result in results.items():
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{test_name}: {status}")
    
    print()
    if all_tests_passed:
        print("🎉 所有诊断测试通过！")
        print("问题可能在于:")
        print("  1. 训练过程中的过拟合")
        print("  2. 验证集与测试集的分布差异")
        print("  3. 训练参数设置不当")
        print("  4. 早停机制过早停止训练")
    else:
        print("⚠️  发现问题，需要修复后再进行训练")
    
    return all_tests_passed

if __name__ == "__main__":
    main() 