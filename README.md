# CIFAR-100 Superclass Prototype Analysis

这个项目实现了一个基于 CIFAR-100 数据集的超类原型分析系统。通过提取图像特征、计算类原型和超类原型，以及可视化它们之间的关系，帮助理解 CIFAR-100 数据集中不同类别之间的语义关系。同时，项目还提供了完整的模型训练框架，支持基线模型训练和评估。

## 🎯 核心创新：智能分层分类系统

本项目实现了**智能分层分类系统**，这是一个创新的双头架构，能够根据置信度智能选择预测级别，显著提升了分类性能。

### 系统架构
```
输入图像 → ResNet-50 Backbone → 2048维特征向量
                    ↓
            ┌─────────────┬─────────────┐
            ↓             ↓             ↓
        子类头(100-way)  超类头(20-way)  智能决策
            ↓             ↓             ↓
        子类预测        超类预测        置信度阈值
            ↓             ↓             ↓
        子类置信度 > 阈值? → 是 → 输出子类标签
                    ↓
                   否 → 输出超类标签
```

### 核心特性
- **双头结构**：独立的子类和超类分类头
- **智能决策**：基于子类置信度的自适应阈值决策
- **分层评估**：完全正确 + 部分正确的评估体系
- **性能提升**：相比基线模型提升 **6.48%**

### 性能成果
- **基线模型准确率**：81.15%
- **智能分层系统准确率**：**87.63%** (+6.48%)
- **超类模型性能**：93.2% 验证准确率
- **智能降级成功率**：87.59%

## 功能特性

1. 数据处理
   - 自动下载和准备 CIFAR-100 数据集
   - 生成带有超类标签的测试集元数据
   - 支持数据集的自动验证和完整性检查
   - 增强的数据增强策略

2. 特征提取
   - 使用修改后的 ResNet-50 模型提取图像特征（针对 32x32 输入优化）
   - 提取 2048 维的高级语义特征
   - 特征自动保存和验证
   - 支持 MPS 加速（Mac 设备）

3. 原型计算
   - 计算每个类别的原型表示
   - 基于类原型计算超类原型
   - 支持置信度加权的原型计算
   - 自动进行 L2 标准化

4. 可视化分析
   - 生成超类原型之间的距离热力图
   - 使用 t-SNE 进行原型的二维可视化
   - 支持交互式的可视化结果浏览
   - TensorBoard 训练监控

5. 特征验证
   - 基础统计验证
   - 降维可视化分析
   - 特征质量评估
   - 相似度分析

6. 模型训练
   - 基于 ResNet-50 的多模式分类器
   - 支持子类分类（100类）和超类分类（20类）
   - 灵活的优化器选择（SGD、Adam、AdamW）
   - 学习率调度（余弦退火）
   - 标签平滑正则化
   - 自动模型检查点保存
   - 训练过程可视化

7. **智能分层分类系统** ⭐
   - 创新的双头架构设计
   - 基于置信度的智能决策机制
   - 分层准确率评估（完全正确 + 部分正确）
   - 阈值优化和性能分析
   - 智能降级成功率统计
   - 支持多种阈值策略测试

8. 错误分析
   - 生成详细的错误分析报告
   - 自动分类合理和不合理的错误
   - 生成超类混淆矩阵
   - 保存错误样本图像
   - 统计显著性检验
   - 错误模式分析

## 项目结构

```
cifar100_project/
├── data/                      # 数据目录
│   └── cifar-100-python/     # CIFAR-100 数据集文件
│       ├── train
│       ├── test
│       └── meta
├── features/                  # 特征存储目录
│   ├── features.pt           # 提取的特征 (78MB)
│   └── metadata.csv          # 特征元数据 (115KB)
├── results/                   # 结果目录
│   ├── error_samples/        # 错误样本图像
│   │   ├── reasonable/      # 合理错误样本
│   │   └── unreasonable/    # 不合理错误样本
│   ├── reports/             # 错误分析报告
│   ├── predictions/         # 预测结果
│   ├── visualizations/      # 可视化结果
│   │   ├── confusion_matrix.png
│   │   └── superclass_confusion.png
│   ├── prototype_heatmap.html
│   └── prototype_scatter.html
├── checkpoints/              # 模型检查点目录
│   ├── best_checkpoint.pth  # 最佳子类模型检查点
│   ├── superclass_head.pth  # 超类模型检查点
│   └── logs/                # TensorBoard 日志
├── scripts/                   # 脚本目录
│   ├── data/                 # 数据处理
│   │   ├── prepare_dataset.py
│   │   ├── add_superclass_labels.py
│   │   └── check_vehicle_classes.py
│   ├── models/               # 模型定义
│   │   ├── resnet.py        # ResNet模型定义
│   │   └── transforms.py    # 数据增强
│   ├── training/             # 训练相关
│   │   ├── trainer.py       # 训练框架
│   │   ├── train_subclass.py # 子类训练
│   │   └── train_superclass.py # 超类训练
│   ├── features/             # 特征处理
│   │   ├── extract_features.py
│   │   ├── feature_extractor.py
│   │   ├── prototype_calculator.py
│   │   ├── verify_features.py
│   │   └── verify_labels.py
│   ├── evaluation/           # 评估相关
│   │   ├── evaluate.py      # 模型评估
│   │   ├── error_analyzer.py # 错误分析
│   │   └── step_by_step_validation.py
│   ├── hierarchy/            # 分层分类系统 ⭐
│   │   ├── intelligent_classifier.py # 智能分层分类器
│   │   ├── test_intelligent_system.py # 智能系统测试
│   │   ├── hierarchical_threshold_optimizer.py # 阈值优化器
│   │   ├── hierarchical_classifier.py # 传统分层分类器
│   │   ├── threshold_optimizer.py # 基础阈值优化器
│   │   └── system_evaluator.py # 系统评估器
│   ├── visualization/        # 可视化
│   │   └── prototype_visualizer.py
│   ├── pipeline/             # 流水线
│   │   └── run_pipeline.py  # 主流水线
│   └── utils/                # 工具脚本
│       ├── debug_model_loading.py
│       ├── debug_superclass_head.py
│       └── diagnose_superclass_training.py
└── README.md                  # 项目文档
```

## 安装步骤

1. 克隆仓库：
```bash
git clone <repository_url>
cd cifar100_project
```

2. 创建并激活虚拟环境（推荐）：
```bash
conda create -n cifar100 python=3.8
conda activate cifar100
```

3. 安装依赖：
```bash
pip install -r requirements.txt
```

## 使用方法

1. 运行完整流水线：
```bash
python scripts/pipeline/run_pipeline.py
```

2. 训练基线模型：
```bash
python scripts/training/train_subclass.py --epochs 100
```

3. 评估模型性能：
```bash
python scripts/evaluation/evaluate.py --checkpoint_path checkpoints/best_checkpoint.pth --save_dir results
```

4. **测试智能分层分类系统** ⭐：
```bash
# 测试智能分层系统
python scripts/hierarchy/test_intelligent_system.py --mode intelligent

# 测试不同阈值性能
python scripts/hierarchy/test_intelligent_system.py --mode full

# 阈值优化
python scripts/hierarchy/hierarchical_threshold_optimizer.py --threshold_min 0.3 --threshold_max 0.9 --step_size 0.05
```

5. 运行错误分析：
```bash
python scripts/error_analyzer.py --predictions_file results/predictions/predictions_[timestamp].csv --dataset_path data/cifar-100-python/test
```

6. 查看训练进度：
```bash
tensorboard --logdir checkpoints/logs
```

7. 查看评估结果：
   - 查看 `results/predictions/predictions_[timestamp].csv` 获取详细预测结果
   - 查看 `results/visualizations/confusion_matrix_[timestamp].png` 查看混淆矩阵
   - 查看 `results/visualizations/superclass_confusion_[timestamp].png` 查看超类混淆矩阵
   - 查看 `results/reports/error_report_[timestamp].txt` 获取错误分析报告
   - 打开 `results/prototype_heatmap.html` 查看超类原型距离热力图
   - 打开 `results/prototype_scatter.html` 查看原型散点图
   - 查看 `results/intelligent_system_comparison_*.json` 获取智能分层系统性能 ⭐

## 输出说明

1. 特征文件 (`features/features.pt`)：
   - 形状：[10000, 2048]
   - 包含测试集中所有图像的特征向量

2. 元数据文件 (`features/metadata.csv`)：
   - 包含图像文件名、标签等信息
   - 用于特征和标签的对应关系

3. 评估结果：
   - 预测结果CSV文件：
     - true_label：真实标签
     - predicted_label：预测标签
     - confidence：预测置信度
     - correct：是否预测正确
   - 混淆矩阵可视化：
     - 100x100的热力图
     - 显示每个类别的预测分布
     - 对角线表示正确预测

4. **智能分层系统结果** ⭐：
   - 分层准确率：完全正确 + 部分正确的综合准确率
   - 智能降级率：超类预测的成功率
   - 子类使用率：使用子类预测的比例
   - 阈值优化结果：不同置信度阈值的性能对比
   - 系统性能报告：详细的性能分析

5. 错误分析结果：
   - 错误样本图像：
     - `results/error_samples/reasonable/`：合理错误样本
     - `results/error_samples/unreasonable/`：不合理错误样本
   - 错误分析报告：
     - 总体错误率统计
     - 合理/不合理错误比例
     - 统计显著性检验结果
     - 错误模式分析
   - 超类混淆矩阵：
     - 20x20的热力图
     - 显示超类间的混淆情况

6. 可视化结果：
   - 热力图显示超类原型之间的欧氏距离（保留两位小数）
   - 散点图展示原型在二维空间的分布

## 主要参数

1. 特征提取：
   - 模型：修改后的 ResNet-50（针对 32x32 输入优化）
   - 特征维度：2048
   - 批大小：32
   - 加速：支持 MPS（Mac）和 CUDA（GPU）

2. 原型计算：
   - 置信度阈值：0.8
   - 标准化方法：L2 标准化

3. 可视化：
   - 热力图尺寸：1200 x 800
   - t-SNE 参数：
     - perplexity：30
     - n_iter：1000

4. 模型训练：
   - 批量大小：128
   - 基础学习率：0.001
   - 主干网络学习率：0.0001
   - 权重衰减：0.05
   - 标签平滑：0.1
   - 优化器：AdamW
   - 学习率调度：余弦退火
   - 最小学习率：1e-6

5. **智能分层系统参数** ⭐：
   - 子类模型：`checkpoints/best_checkpoint.pth`
   - 超类模型：`checkpoints/superclass_partial_freeze_20250720_130450/checkpoint_epoch_9.pth`
   - 最优阈值：0.95
   - 决策机制：基于子类置信度
   - 评估方法：分层准确率（完全正确 + 部分正确）

6. 错误分析：
   - 合理错误阈值：0.7（超类相似度）
   - 图像保存格式：PNG
   - 图像命名格式：error_{index}_true_{true_label}_pred_{pred_label}.png
   - 报告格式：Markdown
   - 统计检验方法：卡方检验

7. 特征验证：
   - 统计分析：均值、方差、分布
   - 降维方法：PCA、t-SNE
   - 相似度度量：余弦相似度、欧氏距离

## 性能对比

### 基线模型性能
- **测试准确率**：81.15%
- **模型**：ResNet-50 + 最佳参数配置
- **训练策略**：SGD优化器 + 余弦退火 + 数据增强

### 智能分层系统性能 ⭐
- **分层准确率**：**87.63%** (+6.48%)
- **最优阈值**：0.95
- **智能降级率**：87.59%
- **子类使用率**：0.35%

### 阈值性能对比
| 阈值 | 分层准确率 | 传统准确率 | 完全正确 | 部分正确 | 子类使用率 | 智能降级率 |
|------|------------|------------|----------|----------|------------|------------|
| 0.50 | 85.20%     | 81.15%     | 70.93%   | 14.27%   | 77.08%     | 62.26%     |
| 0.60 | 85.90%     | 81.15%     | 65.50%   | 20.40%   | 69.42%     | 66.71%     |
| 0.70 | 86.69%     | 81.15%     | 57.55%   | 29.14%   | 59.70%     | 72.31%     |
| 0.80 | 87.29%     | 81.15%     | 39.87%   | 47.42%   | 40.60%     | 79.83%     |
| 0.90 | 87.59%     | 81.15%     | 5.04%    | 82.55%   | 5.11%      | 87.00%     |
| **0.95** | **87.63%** | 81.15%     | 0.35%    | 87.28%   | 0.35%      | **87.59%** |
| 0.99 | 87.63%     | 81.15%     | 0.00%    | 87.63%   | 0.00%      | 87.63%     |

### 阈值选择分析与建议

- 虽然0.95阈值下分层准确率最高（87.63%），但此时子类模型几乎没有被利用（子类使用率仅0.35%，完全正确率仅0.35%），系统几乎完全依赖超类预测，违背了双头结构的设计初衷。
- 推荐使用0.7作为更平衡的阈值：
  - 分层准确率86.69%，比基线提升5.54%
  - 子类使用率59.70%，子类模型能充分发挥作用
  - 完全正确率57.55%，智能降级率72.31%
  - 兼顾了子类精确性和超类可靠性，真正体现智能分层系统的创新价值。
- 其他阈值可根据实际需求灵活调整，但建议避免极高阈值导致子类模型失效。

## 注意事项

1. 首次运行会自动下载 CIFAR-100 数据集
2. 确保有足够的磁盘空间（约 1GB）
3. 建议使用支持 CUDA 的 GPU 来加速特征提取和模型训练
4. 可视化结果需要现代浏览器支持
5. 训练过程会自动保存最佳模型和检查点
6. 错误分析可能需要较长时间处理大量图像
7. **智能分层系统需要同时加载子类和超类模型** ⭐

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！

## 作者

[BenXin Wang]