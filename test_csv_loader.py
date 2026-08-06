import sys
sys.path.insert(0, '.')

from training.csv_loader import CSVDataLoader
import os

samples_dir = 'samples'
os.makedirs(samples_dir, exist_ok=True)

print('生成容量预测示例CSV...')
p1 = CSVDataLoader.save_sample_csv(samples_dir, task='capacity', n_samples=5)
print('  ->', p1)

print('生成HPPC示例CSV...')
p2 = CSVDataLoader.save_sample_csv(samples_dir, task='hppc', n_samples=3)
print('  ->', p2)

print('生成异常检测示例CSV...')
p3 = CSVDataLoader.save_sample_csv(samples_dir, task='anomaly', n_samples=5)
print('  ->', p3)

print()
print('加载容量预测CSV...')
data = CSVDataLoader.load_capacity_data(p1)
print('  X shape:', data['X'].shape)
print('  y_reg shape:', data['y_reg'].shape)
print('  y_cls shape:', data['y_cls'].shape)
print('  meta:', data['meta'])

print()
print('加载HPPC CSV...')
data = CSVDataLoader.load_hppc_data(p2)
print('  X shape:', data['X'].shape)
print('  y shape:', data['y'].shape)
print('  meta:', data['meta'])

print()
print('CSV加载器测试通过!')
