import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """正弦位置编码"""
    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class LearnablePositionalEmbedding(nn.Module):
    """可学习位置嵌入 - 更适合时间序列任务"""
    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.position_embedding = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, d_model] (batch_first模式)
        Returns:
            [batch, seq_len, d_model]
        """
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        pos_emb = self.position_embedding(positions)
        x = x + pos_emb
        return self.dropout(x)


class TimeSeriesTransformer(nn.Module):
    """
    统一时序Transformer模型 - 支持三种任务
    输入: [batch, 3(I/V/T), seq_len]
    共享编码器 + 多任务头设计
    """

    def __init__(self, input_channels=3, d_model=64, nhead=4, num_layers=3,
                 dim_feedforward=128, dropout=0.1, task_type='capacity',
                 pos_encoding_type='learnable'):
        super().__init__()
        self.input_channels = input_channels
        self.d_model = d_model
        self.task_type = task_type
        self.pos_encoding_type = pos_encoding_type

        self.feature_proj = nn.Conv1d(input_channels, d_model, kernel_size=1)

        if pos_encoding_type == 'sinusoidal':
            self.pos_encoder = PositionalEncoding(d_model, max_len=1024, dropout=dropout)
        else:
            self.pos_encoder = LearnablePositionalEmbedding(d_model, max_len=1024, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.capacity_head = CapacityPredictionHead(d_model)
        self.hppc_head = HPPCPulseHead(d_model)
        self.anomaly_head = AnomalyDetectionHead(d_model, input_channels)

    def forward(self, x: torch.Tensor, task_type: str = None) -> tuple:
        """
        Args:
            x: [batch, 3, seq_len]
            task_type: 'capacity', 'hppc', or 'anomaly'
        Returns:
            根据task_type返回对应任务的输出
        """
        task = task_type if task_type else self.task_type

        x = self.feature_proj(x)
        x = x.permute(0, 2, 1)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)

        if task == 'capacity':
            return self.capacity_head(x)
        elif task == 'hppc':
            return self.hppc_head(x)
        elif task == 'anomaly':
            return self.anomaly_head(x)
        else:
            return self.capacity_head(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class CapacityPredictionHead(nn.Module):
    """容量预测 + 缺陷分类任务头"""
    def __init__(self, d_model: int):
        super().__init__()
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.regressor = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 3),
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 3),
        )

    def forward(self, x: torch.Tensor) -> tuple:
        x = x.permute(0, 2, 1)
        x = self.global_pool(x).squeeze(-1)
        reg_out = self.regressor(x)
        cls_out = self.classifier(x)
        return reg_out, cls_out


class HPPCPulseHead(nn.Module):
    """HPPC脉冲分割任务头"""
    def __init__(self, d_model: int):
        super().__init__()
        self.conv_out = nn.Conv1d(d_model, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        logits = self.conv_out(x)
        return logits


class AnomalyDetectionHead(nn.Module):
    """异常检测自编码器任务头"""
    def __init__(self, d_model: int, input_channels: int):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, input_channels),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        recon = self.decoder(x)
        return recon


class MultiTaskTrainer:
    """多任务训练器"""

    def __init__(self, config=None):
        self.model = None
        self.optimizer = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.config = config or type('Config', (), {
            'lr': 0.001,
            'weight_decay': 1e-5,
            'dropout': 0.2,
            'num_layers': 2,
            'nhead': 4,
            'pos_encoding_type': 'learnable',
        })

    def prepare_model(self, task_type: str = 'capacity'):
        self.model = TimeSeriesTransformer(
            task_type=task_type,
            dropout=self.config.dropout,
            num_layers=self.config.num_layers,
            nhead=self.config.nhead,
            pos_encoding_type=getattr(self.config, 'pos_encoding_type', 'learnable'),
        )
        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay
        )
        return self.model

    def train_capacity(self, train_loader, val_loader=None, epochs=40):
        self.model.task_type = 'capacity'
        reg_criterion = nn.MSELoss()
        cls_criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            train_acc = 0.0

            for batch in train_loader:
                x, y_reg, y_cls = batch
                x, y_reg, y_cls = x.to(self.device), y_reg.to(self.device), y_cls.to(self.device)

                self.optimizer.zero_grad()
                reg_out, cls_out = self.model(x, task_type='capacity')

                loss = reg_criterion(reg_out, y_reg) + 0.5 * cls_criterion(cls_out, y_cls)
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item()
                preds = torch.argmax(cls_out, dim=1)
                train_acc += (preds == y_cls).float().mean().item()

            avg_loss = train_loss / len(train_loader)
            avg_acc = train_acc / len(train_loader)
            print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Acc: {avg_acc:.4f}")

            if val_loader:
                self.validate_capacity(val_loader)

    def validate_capacity(self, val_loader):
        self.model.eval()
        reg_criterion = nn.MSELoss()
        cls_criterion = nn.CrossEntropyLoss()
        val_loss = 0.0
        val_acc = 0.0

        with torch.no_grad():
            for batch in val_loader:
                x, y_reg, y_cls = batch
                x, y_reg, y_cls = x.to(self.device), y_reg.to(self.device), y_cls.to(self.device)
                reg_out, cls_out = self.model(x, task_type='capacity')
                loss = reg_criterion(reg_out, y_reg) + 0.5 * cls_criterion(cls_out, y_cls)
                val_loss += loss.item()
                preds = torch.argmax(cls_out, dim=1)
                val_acc += (preds == y_cls).float().mean().item()

        avg_loss = val_loss / len(val_loader)
        avg_acc = val_acc / len(val_loader)
        print(f"Validation - Loss: {avg_loss:.4f}, Acc: {avg_acc:.4f}")

    def train_hppc(self, train_loader, val_loader=None, epochs=30):
        self.model.task_type = 'hppc'
        criterion = nn.BCEWithLogitsLoss()

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0

            for batch in train_loader:
                x, y = batch
                x, y = x.to(self.device), y.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(x, task_type='hppc')
                loss = criterion(logits.squeeze(1), y)
                loss.backward()
                self.optimizer.step()
                train_loss += loss.item()

            avg_loss = train_loss / len(train_loader)
            print(f"Epoch {epoch+1}/{epochs} - HPPC Loss: {avg_loss:.4f}")

    def train_anomaly(self, train_loader, val_loader=None, epochs=40):
        self.model.task_type = 'anomaly'
        criterion = nn.MSELoss()

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0

            for batch in train_loader:
                x = batch[0].to(self.device)
                self.optimizer.zero_grad()
                recon = self.model(x, task_type='anomaly')
                loss = criterion(recon, x.permute(0, 2, 1))
                loss.backward()
                self.optimizer.step()
                train_loss += loss.item()

            avg_loss = train_loss / len(train_loader)
            print(f"Epoch {epoch+1}/{epochs} - Anomaly Loss: {avg_loss:.4f}")

    def save_model(self, filepath: str):
        torch.save(self.model.state_dict(), filepath)

    def export_onnx(self, filepath: str, task_type: str = 'capacity', input_shape: tuple = (1, 3, 128)):
        self.model.eval()
        dummy_input = torch.randn(*input_shape).to(self.device)

        class ONNXWrapper(torch.nn.Module):
            def __init__(self, model, task):
                super().__init__()
                self.model = model
                self.task = task

            def forward(self, x):
                return self.model(x, task_type=self.task)

        wrapper = ONNXWrapper(self.model, task_type)
        wrapper.eval()

        if task_type == 'capacity':
            output_names = ['regression_output', 'classification_output']
        elif task_type == 'hppc':
            output_names = ['pulse_logits']
        elif task_type == 'anomaly':
            output_names = ['reconstructed']
        else:
            output_names = ['output']

        torch.onnx.export(
            wrapper,
            dummy_input,
            filepath,
            opset_version=17,
            input_names=['input'],
            output_names=output_names,
            dynamic_axes={
                'input': {0: 'batch_size'},
                **{name: {0: 'batch_size'} for name in output_names}
            },
            dynamo=False,
        )
        print(f"ONNX模型已导出: {filepath} (任务: {task_type})")
