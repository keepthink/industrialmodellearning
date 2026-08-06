import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, List, Callable, Optional

from .torch_models import TinyCapacityPredictor, HPPCPulseSegmenter, AnomalyAutoencoder


class TrainConfig:
    """训练配置"""

    def __init__(self):
        self.epochs = 40
        self.batch_size = 32
        self.learning_rate = 0.001
        self.weight_decay = 1e-5
        self.device = "cpu"
        self.val_split = 0.2
        self.seed = 42


class TrainingHistory:
    """训练历史记录"""

    def __init__(self):
        self.train_loss = []
        self.val_loss = []
        self.train_metric = []
        self.val_metric = []

    def to_dict(self):
        return {
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "train_metric": self.train_metric,
            "val_metric": self.val_metric,
        }


class BaseTrainer:
    """训练器基类"""

    def __init__(self, config: TrainConfig = None):
        self.config = config or TrainConfig()
        self.history = TrainingHistory()
        self.model = None
        self.optimizer = None
        self.criterion = None
        self._setup_seed()

    def _setup_seed(self):
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)

    def _to_device(self, tensor):
        return tensor.to(self.config.device)

    def train(self, train_loader, val_loader=None,
              on_epoch_end: Optional[Callable] = None) -> TrainingHistory:
        self.model.train()
        best_val_loss = float('inf')

        for epoch in range(self.config.epochs):
            train_loss = 0.0
            train_metric = 0.0
            n_batches = 0

            for batch in train_loader:
                self.optimizer.zero_grad()
                loss, metric = self._train_step(batch)
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item()
                train_metric += metric
                n_batches += 1

            avg_train_loss = train_loss / n_batches
            avg_train_metric = train_metric / n_batches
            self.history.train_loss.append(avg_train_loss)
            self.history.train_metric.append(avg_train_metric)

            avg_val_loss = avg_train_loss
            avg_val_metric = avg_train_metric

            if val_loader:
                avg_val_loss, avg_val_metric = self._validate(val_loader)
                self.history.val_loss.append(avg_val_loss)
                self.history.val_metric.append(avg_val_metric)

                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    self._save_best_weights()

            if on_epoch_end:
                on_epoch_end(epoch + 1, self.config.epochs, avg_train_loss,
                             avg_val_loss, avg_train_metric, avg_val_metric)

        return self.history

    def _train_step(self, batch):
        raise NotImplementedError

    def _validate(self, val_loader):
        self.model.eval()
        total_loss = 0.0
        total_metric = 0.0
        n_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                loss, metric = self._val_step(batch)
                total_loss += loss.item()
                total_metric += metric
                n_batches += 1

        self.model.train()
        return total_loss / n_batches, total_metric / n_batches

    def _val_step(self, batch):
        return self._train_step(batch)

    def _save_best_weights(self):
        pass

    def save_model(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.model.state_dict(), filepath)

    def export_onnx(self, filepath: str, input_shape: tuple):
        self.model.eval()
        dummy_input = torch.randn(*input_shape)
        torch.onnx.export(
            self.model,
            dummy_input,
            filepath,
            opset_version=12,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
        )
        print(f"ONNX模型已导出: {filepath}")


class CapacityPredictorTrainer(BaseTrainer):
    """分容容量预测模型训练器"""

    def __init__(self, config: TrainConfig = None):
        super().__init__(config)
        self.model = TinyCapacityPredictor()
        self.model.to(self.config.device)
        self.optimizer = optim.Adam(self.model.parameters(),
                                    lr=config.learning_rate,
                                    weight_decay=config.weight_decay)
        self.reg_criterion = nn.MSELoss()
        self.cls_criterion = nn.CrossEntropyLoss()
        self.reg_weight = 1.0
        self.cls_weight = 0.5

    def _train_step(self, batch):
        x, y_reg, y_cls = batch
        x = self._to_device(x)
        y_reg = self._to_device(y_reg)
        y_cls = self._to_device(y_cls)

        reg_out, cls_out = self.model(x)

        reg_loss = self.reg_criterion(reg_out, y_reg)
        cls_loss = self.cls_criterion(cls_out, y_cls)
        total_loss = self.reg_weight * reg_loss + self.cls_weight * cls_loss

        _, predicted = torch.max(cls_out, 1)
        accuracy = (predicted == y_cls).float().mean().item()

        return total_loss, accuracy

    def prepare_dataloaders(self, X: np.ndarray, y_reg: np.ndarray, y_cls: np.ndarray):
        n = len(X)
        n_val = int(n * self.config.val_split)
        indices = np.random.permutation(n)
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]

        X_train = torch.FloatTensor(X[train_idx])
        y_reg_train = torch.FloatTensor(y_reg[train_idx])
        y_cls_train = torch.LongTensor(y_cls[train_idx])

        X_val = torch.FloatTensor(X[val_idx])
        y_reg_val = torch.FloatTensor(y_reg[val_idx])
        y_cls_val = torch.LongTensor(y_cls[val_idx])

        train_dataset = TensorDataset(X_train, y_reg_train, y_cls_train)
        val_dataset = TensorDataset(X_val, y_reg_val, y_cls_val)

        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False)

        return train_loader, val_loader


class HPPCPulseTrainer(BaseTrainer):
    """HPPC脉冲分割模型训练器"""

    def __init__(self, config: TrainConfig = None):
        super().__init__(config)
        self.model = HPPCPulseSegmenter()
        self.model.to(self.config.device)
        self.optimizer = optim.Adam(self.model.parameters(),
                                    lr=config.learning_rate,
                                    weight_decay=config.weight_decay)
        self.criterion = nn.BCEWithLogitsLoss()

    def _train_step(self, batch):
        x, y = batch
        x = self._to_device(x)
        y = self._to_device(y)

        logits = self.model(x)
        loss = self.criterion(logits.squeeze(1), y)

        probs = torch.sigmoid(logits.squeeze(1))
        preds = (probs > 0.5).float()
        iou = (preds * y).sum() / ((preds + y).sum() + 1e-6)

        return loss, iou.item()

    def prepare_dataloaders(self, X: np.ndarray, y: np.ndarray):
        n = len(X)
        n_val = int(n * self.config.val_split)
        indices = np.random.permutation(n)
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]

        X_train = torch.FloatTensor(X[train_idx])
        y_train = torch.FloatTensor(y[train_idx])
        X_val = torch.FloatTensor(X[val_idx])
        y_val = torch.FloatTensor(y[val_idx])

        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)

        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False)

        return train_loader, val_loader


class AnomalyDetectorTrainer(BaseTrainer):
    """异常检测自编码器训练器"""

    def __init__(self, config: TrainConfig = None):
        super().__init__(config)
        self.model = AnomalyAutoencoder()
        self.model.to(self.config.device)
        self.optimizer = optim.Adam(self.model.parameters(),
                                    lr=config.learning_rate,
                                    weight_decay=config.weight_decay)
        self.criterion = nn.MSELoss()

    def _train_step(self, batch):
        x = batch[0]
        x = self._to_device(x)

        recon = self.model(x)
        loss = self.criterion(recon, x)

        return loss, 1.0 / (loss.item() + 1e-6)

    def prepare_dataloaders(self, X_train: np.ndarray, X_val: np.ndarray = None):
        X_train_tensor = torch.FloatTensor(X_train)
        train_dataset = TensorDataset(X_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True)

        val_loader = None
        if X_val is not None:
            X_val_tensor = torch.FloatTensor(X_val)
            val_dataset = TensorDataset(X_val_tensor)
            val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False)

        return train_loader, val_loader

    def compute_threshold(self, X_normal: np.ndarray, factor: float = 3.0) -> float:
        self.model.eval()
        errors = []

        with torch.no_grad():
            for i in range(0, len(X_normal), self.config.batch_size):
                batch = X_normal[i:i + self.config.batch_size]
                x = torch.FloatTensor(batch).to(self.config.device)
                recon = self.model(x)
                mse = ((recon - x) ** 2).mean(dim=(1, 2)).cpu().numpy()
                errors.extend(mse.tolist())

        mean_error = np.mean(errors)
        std_error = np.std(errors)
        threshold = mean_error + factor * std_error
        return float(threshold)
