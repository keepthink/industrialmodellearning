import sys
sys.path.insert(0, '.')

import os
os.makedirs('models', exist_ok=True)

import training
assert training.is_torch_available(), "PyTorch不可用"

from training.data_generator import BatteryDataGenerator
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

print('=' * 50)
print('测试1: 容量预测训练')
print('=' * 50)

gen = BatteryDataGenerator(seed=42)
data = gen.generate_capacity_dataset(n_samples=100, seq_len=128)
print('数据生成完成:', data['X'].shape)

trainer = training.MultiTaskTrainer()
trainer.prepare_model(task_type='capacity')
print(f'模型参数: {trainer.model.count_parameters()}')

X = data['X']
y_reg = data['y_reg']
y_cls = data['y_cls']

n_val = int(len(X) * 0.2)
X_train, X_val = X[n_val:], X[:n_val]
y_reg_train, y_reg_val = y_reg[n_val:], y_reg[:n_val]
y_cls_train, y_cls_val = y_cls[n_val:], y_cls[:n_val]

train_dataset = TensorDataset(
    torch.from_numpy(X_train).float(),
    torch.from_numpy(y_reg_train).float(),
    torch.from_numpy(y_cls_train).long()
)
val_dataset = TensorDataset(
    torch.from_numpy(X_val).float(),
    torch.from_numpy(y_reg_val).float(),
    torch.from_numpy(y_cls_val).long()
)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

print('训练5轮...')
for epoch in range(5):
    trainer.model.train()
    train_loss = 0.0
    train_acc = 0.0
    reg_criterion = torch.nn.MSELoss()
    cls_criterion = torch.nn.CrossEntropyLoss()

    for batch in train_loader:
        x, yr, yc = batch
        x, yr, yc = x.to(trainer.device), yr.to(trainer.device), yc.to(trainer.device)
        trainer.optimizer.zero_grad()
        reg_out, cls_out = trainer.model(x, task_type='capacity')
        loss = reg_criterion(reg_out, yr) + 0.5 * cls_criterion(cls_out, yc)
        loss.backward()
        trainer.optimizer.step()
        train_loss += loss.item()
        preds = torch.argmax(cls_out, dim=1)
        train_acc += (preds == yc).float().mean().item()

    avg_loss = train_loss / len(train_loader)
    avg_acc = train_acc / len(train_loader)
    print(f'  Epoch {epoch+1}/5 - Loss: {avg_loss:.4f}, Acc: {avg_acc:.4f}')

print()
print('保存模型...')
pt_path = 'models/unified_transformer_capacity_test.pt'
onnx_path = 'models/unified_transformer_capacity_test.onnx'
trainer.save_model(pt_path)
print(f'  .pt 模型已保存: {pt_path}')

try:
    trainer.export_onnx(onnx_path, task_type='capacity', input_shape=(1, 3, 128))
    print(f'  .onnx 模型已保存: {onnx_path}')
except Exception as e:
    print(f'  ONNX导出失败: {e}')
    import traceback
    traceback.print_exc()

print()
print('=' * 50)
print('测试2: ONNX模型推理')
print('=' * 50)

from ai_models.unified_transformer import UnifiedTransformerModel

model = UnifiedTransformerModel()
model.load_from_onnx(onnx_path)
print('ONNX模型加载:', model.is_loaded)

test_data = np.random.randn(2, 3, 128).astype(np.float32)
result = model.predict(test_data, task_type='capacity')
print('预测结果:')
print('  容量:', [f'{x:.4f}' for x in result['capacity']])
print('  缺陷类型:', result['defect_label'])
print('  模型来源:', result['model_source'])

print()
print('=' * 50)
print('测试3: PyTorch(.pt)模型推理')
print('=' * 50)

model2 = UnifiedTransformerModel()
model2.load_from_torch(pt_path)
print('PyTorch模型加载:', model2.is_loaded)

result2 = model2.predict(test_data, task_type='capacity')
print('预测结果:')
print('  容量:', [f'{x:.4f}' for x in result2['capacity']])
print('  缺陷类型:', result2['defect_label'])
print('  模型来源:', result2['model_source'])

print()
print('=' * 50)
print('所有测试通过!')
print('=' * 50)
