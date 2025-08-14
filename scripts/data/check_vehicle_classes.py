#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Check vehicle classes in CIFAR-100.
"""

import os
import pickle
import pandas as pd
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO,
                   format='%(asctime)s - %(levelname)s - %(message)s')

def load_cifar100_meta(data_root='../../data'):
    """Load CIFAR-100 metadata."""
    try:
        meta_file = os.path.join(data_root, 'cifar-100-python', 'meta')
        with open(meta_file, 'rb') as f:
            meta = pickle.load(f)
            return meta['fine_label_names'], meta['coarse_label_names']
    except Exception as e:
        logging.error(f"Error loading CIFAR-100 metadata: {e}")
        raise

def load_cifar100_test(data_root='../../data'):
    """Load CIFAR-100 test set data."""
    try:
        test_file = os.path.join(data_root, 'cifar-100-python', 'test')
        with open(test_file, 'rb') as f:
            test_data = pickle.load(f, encoding='bytes')
            return test_data[b'fine_labels'], test_data[b'coarse_labels']
    except Exception as e:
        logging.error(f"Error loading CIFAR-100 test data: {e}")
        raise

def check_vehicle_mapping(data_dir):
    """检查车辆类别映射
    
    Args:
        data_dir: 数据目录路径
    
    Returns:
        dict: 包含车辆类别映射的字典
    """
    try:
        data_dir = Path(data_dir)
        
        # Load metadata
        fine_names, coarse_names = load_cifar100_meta(data_dir)
        fine_labels, coarse_labels = load_cifar100_test(data_dir)
        
        # Create mapping
        class_mapping = {}
        for fine_idx, coarse_idx in zip(fine_labels, coarse_labels):
            fine_name = fine_names[fine_idx]
            coarse_name = coarse_names[coarse_idx]
            if coarse_name not in class_mapping:
                class_mapping[coarse_name] = set()
            class_mapping[coarse_name].add(fine_name)
        
        # Get vehicle classes
        vehicles_1 = sorted(class_mapping['vehicles_1'])
        vehicles_2 = sorted(class_mapping['vehicles_2'])
        
        logging.info("\nVehicles_1 classes:")
        logging.info(vehicles_1)
        logging.info("\nVehicles_2 classes:")
        logging.info(vehicles_2)
        
        return {
            'vehicles_1': vehicles_1,
            'vehicles_2': vehicles_2,
            'pickup_truck_superclass': 'vehicles_1' if 'pickup_truck' in vehicles_1 else 'vehicles_2'
        }

    except Exception as e:
        logging.error(f"Check failed: {e}")
        raise

def main():
    """Main function."""
    check_vehicle_mapping('./data')

if __name__ == '__main__':
    main() 