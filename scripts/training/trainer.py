import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms, datasets
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path
import json
from tqdm import tqdm
from datetime import datetime

# 导入RAdam优化器
from torch.optim import RAdam

# 导入Cutout
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.transforms import Cutout

# 导入数据增强
from models.transforms import MixUp

class BaselineTrainer:
    def __init__(self, model, config):
        """
        Args:
            model: ModifiedResNet50 实例
            config: 训练配置字典
        """
        self.model = model
        self.config = config
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # 初始化 MixUp
        self.mixup = MixUp(
            alpha=config.get('mixup_alpha', 1.0),
            prob=config.get('mixup_prob', 1.0)
        )
        self.use_mixup = config.get('use_mixup', True)
        
        # 生成时间戳用于区分不同的训练
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 确保模型处于子类模式
        self.model.set_mode('subclass_only')
        
        # 初始化优化器
        optimizer_type = config.get('optimizer_type', 'sgd')  # 默认使用SGD
        if optimizer_type == 'sgd':
            self.optimizer = optim.SGD([
                {'params': self.model.features.parameters(), 'lr': config.get('backbone_lr', 0.01), 'initial_lr': config.get('backbone_lr', 0.01)},
                {'params': self.model.subclass_head.parameters(), 'lr': config.get('learning_rate', 0.1), 'initial_lr': config.get('learning_rate', 0.1)}
            ], momentum=config.get('momentum', 0.9),
               nesterov=config.get('nesterov', True),
               weight_decay=config.get('weight_decay', 5e-4))
        elif optimizer_type == 'adamw':
            self.optimizer = optim.AdamW([
                {'params': self.model.features.parameters(), 'lr': config['backbone_lr'], 'initial_lr': config['backbone_lr']},
                {'params': self.model.subclass_head.parameters(), 'lr': config['learning_rate'], 'initial_lr': config['learning_rate']}
            ], weight_decay=config['weight_decay'],
               betas=config.get('betas', (0.9, 0.999)),
               eps=config.get('eps', 1e-8))
        else:
            self.optimizer = optim.Adam([
                {'params': self.model.features.parameters(), 'lr': config['backbone_lr'], 'initial_lr': config['backbone_lr']},
                {'params': self.model.subclass_head.parameters(), 'lr': config['learning_rate'], 'initial_lr': config['learning_rate']}
            ], weight_decay=config['weight_decay'])
        
        # 初始化学习率调度器
        scheduler_type = config.get('lr_scheduler', 'step')
        if scheduler_type == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=config.get('lr_step_size', 10),  # 每10个epoch
                gamma=config.get('lr_gamma', 0.8),  # 衰减20%
            )
        elif scheduler_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, 
                T_max=config['epochs'] - config.get('warmup_epochs', 0),
                eta_min=config.get('min_lr', 1e-6)
            )
        elif scheduler_type == 'cosine_warmup':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, 
                T_max=config['epochs'] - config.get('warmup_epochs', 0),
                eta_min=config.get('min_lr', 1e-6)
            )
        
        # 损失函数（带标签平滑）
        self.criterion = nn.CrossEntropyLoss(label_smoothing=config.get('label_smoothing', 0.0))
        
        # 创建保存目录
        self.save_dir = Path(config['save_dir'])
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # 为当前训练创建专门的目录
        self.train_dir = self.save_dir / f'train_{self.timestamp}'
        self.train_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建TensorBoard日志目录
        self.log_dir = self.train_dir / 'logs'
        self.writer = SummaryWriter(self.log_dir)
        
        # 初始化数据加载器
        self._setup_dataloaders()
        
        # 记录训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }
        
        # 保存配置
        self.save_config()
        
        # 记录训练配置到TensorBoard
        self.writer.add_text('Configuration', str(self.config))
        
        # 早停相关属性
        self.patience = config.get('early_stopping_patience', 10)  # 早停耐心值
        self.best_val_loss = float('inf')  # 最佳验证损失
        self.patience_counter = 0  # 早停计数器
        self.early_stopping = False  # 早停标志
    
    def _setup_dataloaders(self):
        """设置数据加载器"""
        # 导入Cutout
        import sys
        import os
        sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
        from models.transforms import Cutout
        
        # 基础数据预处理
        basic_transform = [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ]
        
        # Cutout转换（增强强度）
        cutout_transform = [
            Cutout(
                n_holes=2,           # 增加到2个遮挡区域
                length=16,           # 增加遮挡区域大小
                p=0.7               # 提高应用概率
            )
        ] if self.config.get('use_cutout', True) else []
        
        # 组合变换
        train_transform = transforms.Compose(
            basic_transform + [
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
            ] + cutout_transform  # Cutout需要在归一化之后应用
        )
        
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        
        # 加载CIFAR100数据集
        full_train_dataset = datasets.CIFAR100(
            root='./data',
            train=True,
            download=True,
            transform=train_transform
        )
        
        # 将训练集分成训练集和验证集（90%训练，10%验证）
        train_size = int(0.9 * len(full_train_dataset))  # 45,000张图片用于训练
        val_size = len(full_train_dataset) - train_size   # 5,000张图片用于验证
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_train_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42)  # 固定随机种子以确保可重复性
        )
        
        # 加载测试集
        test_dataset = datasets.CIFAR100(
            root='./data',
            train=False,
            download=True,
            transform=test_transform
        )
        
        # 创建数据加载器
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=self.config['num_workers'],
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=self.config['num_workers'],
            pin_memory=True
        )
        
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=self.config['num_workers'],
            pin_memory=True
        )
    
    def save_config(self):
        """保存训练配置"""
        config_path = self.train_dir / 'config.json'
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=4)
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (images, targets) in enumerate(self.train_loader):
            images, targets = images.to(self.device), targets.to(self.device)
            
            if self.use_mixup:
                # 应用 MixUp
                mixed_images, targets_a, targets_b, lam = self.mixup(images, targets)
                
                # 前向传播
                outputs = self.model(mixed_images)
                
                # 计算混合损失
                loss = lam * self.criterion(outputs['logits'], targets_a) + \
                       (1 - lam) * self.criterion(outputs['logits'], targets_b)
                
                # 对于准确率计算，我们使用混合权重较大的那个标签
                targets_for_acc = torch.where(torch.tensor(lam >= 0.5, device=self.device).expand_as(targets_a),
                                           targets_a, targets_b)
            else:
                # 不使用 MixUp 的普通训练
                outputs = self.model(images)
                loss = self.criterion(outputs['logits'], targets)
                targets_for_acc = targets
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 统计
            current_loss = loss.item()
            total_loss += current_loss
            pred = outputs['logits'].argmax(dim=1)
            correct += pred.eq(targets_for_acc).sum().item()
            total += targets.size(0)
            
            # 只打印训练步骤和损失值
            print(f'训练步骤 {batch_idx + 1}: loss: {current_loss:.4f}')
        
        return total_loss / len(self.train_loader), correct / total
    
    @torch.no_grad()
    def validate(self):
        """验证模型性能"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(self.val_loader, desc=f'Validating')
        for images, targets in pbar:
            images, targets = images.to(self.device), targets.to(self.device)
            
            # 前向传播
            outputs = self.model(images)
            loss = self.criterion(outputs['logits'], targets)
            
            # 统计
            total_loss += loss.item()
            pred = outputs['logits'].argmax(dim=1)
            correct += pred.eq(targets).sum().item()
            total += targets.size(0)
            
            # 更新进度条
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 
                            'acc': f'{100.*correct/total:.2f}%'})
        
        return total_loss / len(self.val_loader), correct / total
    
    def save_checkpoint(self, epoch, val_acc):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_acc': val_acc,
            'history': self.history
        }
        
        # 在训练专属目录下保存检查点
        torch.save(checkpoint, self.train_dir / f'checkpoint_epoch_{epoch}.pth')
        
        # 如果是最佳模型，单独保存
        if not self.history['val_acc'] or val_acc > max(self.history['val_acc']):
            torch.save(checkpoint, self.train_dir / 'best_model.pth')
    
    def plot_training_history(self):
        """绘制训练历史曲线"""
        # 创建图表目录
        plot_dir = self.train_dir / 'plots'
        plot_dir.mkdir(exist_ok=True)
        
        # 设置Seaborn样式
        sns.set_style("whitegrid")
        
        # 创建子图 - 修改为2x2布局以匹配超类训练格式
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # 1. 损失曲线
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss')
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # 2. 准确率曲线 - 修改为百分比显示
        ax2.plot(epochs, [acc*100 for acc in self.history['train_acc']], 'b-', label='Training Accuracy')
        ax2.plot(epochs, [acc*100 for acc in self.history['val_acc']], 'r-', label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        # 3. 学习率曲线
        if self.history['learning_rates']:
            backbone_lrs = [lr_pair[0] for lr_pair in self.history['learning_rates']]
            head_lrs = [lr_pair[1] for lr_pair in self.history['learning_rates']]
            ax3.plot(epochs, backbone_lrs, 'g-', label='Backbone LR', alpha=0.7)
            ax3.plot(epochs, head_lrs, 'orange', label='Head LR', alpha=0.7)
            ax3.set_title('Learning Rate Schedule')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Learning Rate')
            ax3.set_yscale('log')
            ax3.legend()
            ax3.grid(True)
        
        # 4. 验证准确率分布 - 新增
        if len(self.history['val_acc']) > 1:
            ax4.hist(self.history['val_acc'], bins=20, alpha=0.7, color='purple')
            ax4.set_title('Validation Accuracy Distribution')
            ax4.set_xlabel('Accuracy')
            ax4.set_ylabel('Frequency')
            ax4.grid(True)
        
        # 保存图表（使用时间戳）
        plt.tight_layout()
        plt.savefig(plot_dir / f'training_history_{self.timestamp}.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def update_history(self, train_loss, train_acc, val_loss, val_acc):
        """更新训练历史"""
        self.history['train_loss'].append(train_loss)
        self.history['train_acc'].append(train_acc)
        self.history['val_loss'].append(val_loss)
        self.history['val_acc'].append(val_acc)
        
        # 记录当前学习率
        current_lrs = [group['lr'] for group in self.optimizer.param_groups]
        self.history['learning_rates'].append(current_lrs)
    
    def update_tensorboard(self, epoch, train_loss, train_acc, val_loss, val_acc):
        """更新TensorBoard"""
        # 记录损失
        self.writer.add_scalar('Loss/train', train_loss, epoch)
        self.writer.add_scalar('Loss/val', val_loss, epoch)
        
        # 记录准确率
        self.writer.add_scalar('Accuracy/train', train_acc, epoch)
        self.writer.add_scalar('Accuracy/val', val_acc, epoch)
        
        # 记录学习率
        for i, lr in enumerate(self.history['learning_rates'][-1]):
            name = 'Backbone' if i == 0 else 'Classifier'
            self.writer.add_scalar(f'Learning_Rate/{name}', lr, epoch)
        
        # 每个epoch结束后添加直方图
        for name, param in self.model.named_parameters():
            self.writer.add_histogram(f'Parameters/{name}', param.data, epoch)
            if param.grad is not None:
                self.writer.add_histogram(f'Gradients/{name}', param.grad, epoch)
    
    def train(self):
        """完整训练流程"""
        best_val_acc = 0
        warmup_epochs = self.config.get('warmup_epochs', 0)
        
        for epoch in range(self.config['epochs']):
            print(f"\nEpoch {epoch+1}/{self.config['epochs']}")
            
            # 学习率预热
            if epoch < warmup_epochs:
                lr_scale = min(1., float(epoch + 1) / warmup_epochs)
                for pg in self.optimizer.param_groups:
                    pg['lr'] = lr_scale * pg['initial_lr']
            
            # 1. 训练一个epoch
            train_loss, train_acc = self.train_epoch()
            
            # 2. 验证
            val_loss, val_acc = self.validate()
            
            # 3. 更新历史记录
            self.update_history(train_loss, train_acc, val_loss, val_acc)
            
            # 4. 更新TensorBoard
            self.update_tensorboard(epoch, train_loss, train_acc, val_loss, val_acc)
            
            # 5. 学习率调度（在预热期后）
            if epoch >= warmup_epochs and hasattr(self, 'scheduler'):
                self.scheduler.step()
            
            # 6. 保存检查点和训练历史图表
            self.save_checkpoint(epoch, val_acc)
            self.plot_training_history()  # 每个epoch都保存训练历史图表
            
            # 打印当前epoch的结果
            print(f"\nResults:")
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%")
            
            # 更新最佳精度
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                print(f"New best validation accuracy: {best_val_acc*100:.2f}%")
            
            # 早停检查
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"\nEarly stopping triggered! No improvement in validation loss for {self.patience} epochs.")
                    self.early_stopping = True
                    break
        
        # 训练结束，关闭TensorBoard writer
        self.writer.close()
        
        # 只在训练结束时保存训练曲线
        self.plot_training_history()
        
        return best_val_acc 