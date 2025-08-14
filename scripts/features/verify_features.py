import torch
import pandas as pd
from pathlib import Path

def verify_features(features_dir):
    """验证提取的特征
    
    Args:
        features_dir (str or Path): 特征文件目录
    """
    features_dir = Path(features_dir)
    
    # 加载特征
    features = torch.load(features_dir / 'features.pt')
    print("特征张量形状:", features.shape)
    
    # 检查特征值范围
    print("\n特征统计信息:")
    print(f"最小值: {features.min().item():.4f}")
    print(f"最大值: {features.max().item():.4f}")
    print(f"平均值: {features.mean().item():.4f}")
    print(f"标准差: {features.std().item():.4f}")
    
    # 加载并显示元数据前几行
    metadata = pd.read_csv(features_dir / 'metadata.csv')
    print("\n元数据前5行:")
    print(metadata.head())
    
    return {
        'shape': features.shape,
        'min': features.min().item(),
        'max': features.max().item(),
        'mean': features.mean().item(),
        'std': features.std().item(),
        'metadata_samples': len(metadata)
    }

if __name__ == "__main__":
    verify_features('./features') 