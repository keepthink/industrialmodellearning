import os
import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                             QLabel, QSpinBox, QDoubleSpinBox, QComboBox,
                             QGroupBox, QProgressBar, QTextEdit, QSplitter,
                             QFileDialog, QMessageBox, QFormLayout, QCheckBox,
                             QToolTip)
from PyQt5.QtCore import Qt, QThread, pyqtSignal

from training import BatteryDataGenerator, TrainConfig
from training import is_torch_available
from utils.report_exporter import logger

QToolTip.setFont(pg.QtGui.QFont('SansSerif', 10))

pg.setConfigOptions(antialias=True, background='w', foreground='k')


class TrainingWorker(QThread):
    """后台训练线程"""
    progress = pyqtSignal(int, int, float, float, float, float)
    finished = pyqtSignal(dict)
    log = pyqtSignal(str)

    def __init__(self, task_type: str, dataset: dict, config: TrainConfig, output_dir: str):
        super().__init__()
        self.task_type = task_type
        self.dataset = dataset
        self.config = config
        self.output_dir = output_dir
        self._is_running = True

    def run(self):
        try:
            if self.task_type == "capacity":
                self._train_capacity()
            elif self.task_type == "hppc":
                self._train_hppc()
            elif self.task_type == "anomaly":
                self._train_anomaly()
        except Exception as e:
            self.log.emit(f"训练出错: {str(e)}")
            import traceback
            traceback.print_exc()

    def _train_capacity(self):
        self.log.emit("开始训练容量预测任务 (统一Transformer)...")
        import training
        if not training.is_torch_available():
            self.log.emit("错误: 未检测到PyTorch")
            return
        trainer = training.MultiTaskTrainer(self.config)
        trainer.prepare_model(task_type='capacity')
        self.log.emit(f"模型参数: {trainer.model.count_parameters()}")
        self.log.emit(f"模型配置: dropout={self.config.dropout}, layers={self.config.num_layers}, nhead={self.config.nhead}, seq_len={self.config.seq_len}, pos_encoding={getattr(self.config, 'pos_encoding_type', 'learnable')}")

        X = self.dataset["X"]
        y_reg = self.dataset["y_reg"]
        y_cls = self.dataset["y_cls"]

        n_val = int(len(X) * 0.2)
        X_train, X_val = X[n_val:], X[:n_val]
        y_reg_train, y_reg_val = y_reg[n_val:], y_reg[:n_val]
        y_cls_train, y_cls_val = y_cls[n_val:], y_cls[:n_val]

        import torch
        from torch.utils.data import DataLoader, TensorDataset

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

        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False)

        for epoch in range(self.config.epochs):
            trainer.model.train()
            train_loss = 0.0
            train_acc = 0.0
            reg_criterion = torch.nn.MSELoss()
            cls_criterion = torch.nn.CrossEntropyLoss()

            for batch in train_loader:
                x, y_reg, y_cls = batch
                x, y_reg, y_cls = x.to(trainer.device), y_reg.to(trainer.device), y_cls.to(trainer.device)
                trainer.optimizer.zero_grad()
                reg_out, cls_out = trainer.model(x, task_type='capacity')
                loss = reg_criterion(reg_out, y_reg) + 0.5 * cls_criterion(cls_out, y_cls)
                loss.backward()
                trainer.optimizer.step()
                train_loss += loss.item()
                preds = torch.argmax(cls_out, dim=1)
                train_acc += (preds == y_cls).float().mean().item()

            avg_loss = train_loss / len(train_loader)
            avg_acc = train_acc / len(train_loader)

            trainer.model.eval()
            val_loss = 0.0
            val_acc = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    x, y_reg, y_cls = batch
                    x, y_reg, y_cls = x.to(trainer.device), y_reg.to(trainer.device), y_cls.to(trainer.device)
                    reg_out, cls_out = trainer.model(x, task_type='capacity')
                    loss = reg_criterion(reg_out, y_reg) + 0.5 * cls_criterion(cls_out, y_cls)
                    val_loss += loss.item()
                    preds = torch.argmax(cls_out, dim=1)
                    val_acc += (preds == y_cls).float().mean().item()

            val_loss_avg = val_loss / len(val_loader)
            val_acc_avg = val_acc / len(val_loader)

            self.progress.emit(epoch + 1, self.config.epochs, avg_loss, val_loss_avg, avg_acc, val_acc_avg)
            self.log.emit(f"Epoch {epoch+1}/{self.config.epochs} - 训练损失: {avg_loss:.6f}, 验证损失: {val_loss_avg:.6f}, 训练准确率: {avg_acc:.4f}, 验证准确率: {val_acc_avg:.4f}")

        model_path = os.path.join(self.output_dir, "unified_transformer_capacity.pt")
        trainer.save_model(model_path)
        self.log.emit(f"PyTorch模型已保存: {model_path}")

        onnx_path = os.path.join(self.output_dir, "unified_transformer_capacity.onnx")
        trainer.export_onnx(onnx_path, task_type='capacity', input_shape=(1, 3, self.config.seq_len))
        self.log.emit(f"ONNX模型已导出: {onnx_path}")

        self.finished.emit({
            "task_type": "capacity",
            "model_path": model_path,
            "onnx_path": onnx_path,
        })

    def _train_hppc(self):
        self.log.emit("开始训练HPPC脉冲解析任务 (统一Transformer)...")
        import training
        if not training.is_torch_available():
            self.log.emit("错误: 未检测到PyTorch")
            return
        trainer = training.MultiTaskTrainer(self.config)
        trainer.prepare_model(task_type='hppc')
        self.log.emit(f"模型参数: {trainer.model.count_parameters()}")
        self.log.emit(f"模型配置: dropout={self.config.dropout}, layers={self.config.num_layers}, nhead={self.config.nhead}, seq_len={self.config.seq_len}, pos_encoding={getattr(self.config, 'pos_encoding_type', 'learnable')}")

        X = self.dataset["X"]
        y = self.dataset["y"]

        n_val = int(len(X) * 0.2)
        X_train, X_val = X[n_val:], X[:n_val]
        y_train, y_val = y[n_val:], y[:n_val]

        import torch
        from torch.utils.data import DataLoader, TensorDataset

        train_dataset = TensorDataset(
            torch.from_numpy(X_train).float(),
            torch.from_numpy(y_train).float()
        )
        val_dataset = TensorDataset(
            torch.from_numpy(X_val).float(),
            torch.from_numpy(y_val).float()
        )

        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False)

        criterion = torch.nn.BCEWithLogitsLoss()

        for epoch in range(self.config.epochs):
            trainer.model.train()
            train_loss = 0.0

            for batch in train_loader:
                x, y = batch
                x, y = x.to(trainer.device), y.to(trainer.device)
                trainer.optimizer.zero_grad()
                logits = trainer.model(x, task_type='hppc')
                loss = criterion(logits.squeeze(1), y)
                loss.backward()
                trainer.optimizer.step()
                train_loss += loss.item()

            avg_loss = train_loss / len(train_loader)

            trainer.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    x, y = batch
                    x, y = x.to(trainer.device), y.to(trainer.device)
                    logits = trainer.model(x, task_type='hppc')
                    loss = criterion(logits.squeeze(1), y)
                    val_loss += loss.item()

            val_loss_avg = val_loss / len(val_loader)

            self.progress.emit(epoch + 1, self.config.epochs, avg_loss, val_loss_avg, 0, 0)
            self.log.emit(f"Epoch {epoch+1}/{self.config.epochs} - 训练损失: {avg_loss:.6f}, 验证损失: {val_loss_avg:.6f}")

        model_path = os.path.join(self.output_dir, "unified_transformer_hppc.pt")
        trainer.save_model(model_path)
        self.log.emit(f"PyTorch模型已保存: {model_path}")

        onnx_path = os.path.join(self.output_dir, "unified_transformer_hppc.onnx")
        trainer.export_onnx(onnx_path, task_type='hppc', input_shape=(1, 3, self.config.seq_len))
        self.log.emit(f"ONNX模型已导出: {onnx_path}")

        self.finished.emit({
            "task_type": "hppc",
            "model_path": model_path,
            "onnx_path": onnx_path,
        })

    def _train_anomaly(self):
        self.log.emit("开始训练异常检测任务 (统一Transformer)...")
        import training
        if not training.is_torch_available():
            self.log.emit("错误: 未检测到PyTorch")
            return
        trainer = training.MultiTaskTrainer(self.config)
        trainer.prepare_model(task_type='anomaly')
        self.log.emit(f"模型参数: {trainer.model.count_parameters()}")
        self.log.emit(f"模型配置: dropout={self.config.dropout}, layers={self.config.num_layers}, nhead={self.config.nhead}, seq_len={self.config.seq_len}, pos_encoding={getattr(self.config, 'pos_encoding_type', 'learnable')}")

        X_train = self.dataset["X_train"]

        n_val = int(len(X_train) * 0.2)
        X_tr, X_val = X_train[n_val:], X_train[:n_val]

        import torch
        from torch.utils.data import DataLoader, TensorDataset

        train_dataset = TensorDataset(torch.from_numpy(X_tr).float())
        val_dataset = TensorDataset(torch.from_numpy(X_val).float())

        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False)

        criterion = torch.nn.MSELoss()

        for epoch in range(self.config.epochs):
            trainer.model.train()
            train_loss = 0.0

            for batch in train_loader:
                x = batch[0].to(trainer.device)
                trainer.optimizer.zero_grad()
                recon = trainer.model(x, task_type='anomaly')
                loss = criterion(recon, x.permute(0, 2, 1))
                loss.backward()
                trainer.optimizer.step()
                train_loss += loss.item()

            avg_loss = train_loss / len(train_loader)

            trainer.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    x = batch[0].to(trainer.device)
                    recon = trainer.model(x, task_type='anomaly')
                    loss = criterion(recon, x.permute(0, 2, 1))
                    val_loss += loss.item()

            val_loss_avg = val_loss / len(val_loader)

            self.progress.emit(epoch + 1, self.config.epochs, avg_loss, val_loss_avg, 0, 0)
            self.log.emit(f"Epoch {epoch+1}/{self.config.epochs} - 训练损失: {avg_loss:.6f}, 验证损失: {val_loss_avg:.6f}")

        model_path = os.path.join(self.output_dir, "unified_transformer_anomaly.pt")
        trainer.save_model(model_path)
        self.log.emit(f"PyTorch模型已保存: {model_path}")

        onnx_path = os.path.join(self.output_dir, "unified_transformer_anomaly.onnx")
        trainer.export_onnx(onnx_path, task_type='anomaly', input_shape=(1, 3, self.config.seq_len))
        self.log.emit(f"ONNX模型已导出: {onnx_path}")

        X_test_normal = self.dataset["X_test_normal"]
        X_test_anomaly = self.dataset["X_test_anomaly"]

        trainer.model.eval()
        errors = []
        with torch.no_grad():
            for i in range(len(X_test_normal)):
                x = torch.from_numpy(X_test_normal[i:i+1]).float().to(trainer.device)
                recon = trainer.model(x, task_type='anomaly')
                mse = torch.mean((x.permute(0, 2, 1) - recon) ** 2).item()
                errors.append(mse)

        threshold = np.mean(errors) + 3 * np.std(errors)
        self.log.emit(f"计算得到异常阈值: {threshold:.6f}")

        threshold_path = os.path.join(self.output_dir, "anomaly_threshold.txt")
        with open(threshold_path, 'w') as f:
            f.write(str(threshold))
        self.log.emit(f"阈值已保存: {threshold_path}")

        self.finished.emit({
            "task_type": "anomaly",
            "model_path": model_path,
            "onnx_path": onnx_path,
            "threshold": threshold,
        })


class TrainingWorkbench(QWidget):
    """模型训练工作台 - 使用统一Transformer模型"""

    def __init__(self, model_manager, parent=None):
        super().__init__(parent)
        self.model_manager = model_manager
        self.generator = BatteryDataGenerator()
        self.current_dataset = None
        self.training_worker = None
        self._setup_ui()

    def _setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(5, 5, 5, 5)
        main_layout.setSpacing(5)

        left_panel = QWidget()
        left_panel.setFixedWidth(320)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(5, 5, 5, 5)
        left_layout.setSpacing(8)

        model_group = QGroupBox("选择训练任务")
        model_layout = QVBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "容量预测 - 电芯分容容量缺陷预测",
            "HPPC解析 - HPPC脉冲自动解析",
            "异常检测 - 电芯老化异常安全预警",
        ])
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        model_layout.addWidget(self.model_combo)
        model_group.setLayout(model_layout)
        left_layout.addWidget(model_group)

        data_group = QGroupBox("数据准备")
        data_layout = QVBoxLayout()

        self.n_samples_spin = QSpinBox()
        self.n_samples_spin.setRange(50, 10000)
        self.n_samples_spin.setValue(500)
        data_layout.addWidget(QLabel("样本数量:"))
        data_layout.addWidget(self.n_samples_spin)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 9999)
        self.seed_spin.setValue(42)
        data_layout.addWidget(QLabel("随机种子:"))
        data_layout.addWidget(self.seed_spin)

        self.generate_btn = QPushButton("生成模拟训练数据")
        self.generate_btn.clicked.connect(self._generate_dataset)
        self.generate_btn.setStyleSheet("background-color: #2196f3; color: white; padding: 8px;")
        data_layout.addWidget(self.generate_btn)

        self.load_data_btn = QPushButton("从CSV加载数据")
        self.load_data_btn.clicked.connect(self._load_dataset)
        self.load_data_btn.setStyleSheet("padding: 8px;")
        data_layout.addWidget(self.load_data_btn)

        self.load_multi_btn = QPushButton("从多个CSV加载数据")
        self.load_multi_btn.clicked.connect(self._load_multiple_datasets)
        self.load_multi_btn.setStyleSheet("padding: 8px; background-color: #00bcd4; color: white;")
        data_layout.addWidget(self.load_multi_btn)

        self.sample_csv_btn = QPushButton("生成CSV格式示例")
        self.sample_csv_btn.clicked.connect(self._generate_sample_csv)
        self.sample_csv_btn.setStyleSheet("padding: 6px; background-color: #9c27b0; color: white;")
        data_layout.addWidget(self.sample_csv_btn)

        self.check_torch_btn = QPushButton("检测PyTorch环境")
        self.check_torch_btn.clicked.connect(self._check_torch_env)
        self.check_torch_btn.setStyleSheet("padding: 6px; background-color: #ff9800; color: white;")
        data_layout.addWidget(self.check_torch_btn)

        self.data_info_label = QLabel("数据状态: 未生成")
        self.data_info_label.setStyleSheet("color: #f44336;")
        data_layout.addWidget(self.data_info_label)

        data_group.setLayout(data_layout)
        left_layout.addWidget(data_group)

        param_group = QGroupBox("训练参数")
        param_form = QFormLayout()

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 200)
        self.epochs_spin.setValue(40)
        param_form.addRow("训练轮次:", self.epochs_spin)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(4, 256)
        self.batch_spin.setValue(32)
        param_form.addRow("批次大小:", self.batch_spin)

        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setRange(1e-5, 1.0)
        self.lr_spin.setDecimals(5)
        self.lr_spin.setSingleStep(0.0001)
        self.lr_spin.setValue(0.001)
        param_form.addRow("学习率:", self.lr_spin)

        param_group.setLayout(param_form)
        left_layout.addWidget(param_group)

        struct_group = QGroupBox("模型结构参数")
        struct_form = QFormLayout()

        self.dropout_spin = QDoubleSpinBox()
        self.dropout_spin.setRange(0.0, 0.5)
        self.dropout_spin.setDecimals(2)
        self.dropout_spin.setSingleStep(0.05)
        self.dropout_spin.setValue(0.2)
        self.dropout_spin.setToolTip(
            "Dropout概率(0~0.5)\n"
            "作用: 正则化手段，随机丢弃部分神经元，抑制过拟合\n"
            "取值建议:\n"
            "- 小样本(<500): 0.2~0.3\n"
            "- 中等样本: 0.1~0.2\n"
            "- 大样本: 0.05~0.1\n"
            "推荐: 0.2"
        )
        struct_form.addRow("Dropout概率:", self.dropout_spin)

        self.num_layers_combo = QComboBox()
        self.num_layers_combo.addItems([str(i) for i in range(1, 9)])
        self.num_layers_combo.setCurrentIndex(1)
        self.num_layers_combo.setToolTip(
            "Transformer编码器层数(1~8)\n"
            "作用: 控制模型深度，层数越多特征提取能力越强\n"
            "取值建议:\n"
            "- 简单任务/小样本: 1~2层\n"
            "- 复杂任务/中等样本: 3~4层\n"
            "- 大规模数据: 5~8层\n"
            "推荐: 2层(适配500条电芯小样本)"
        )
        struct_form.addRow("编码器层数:", self.num_layers_combo)

        self.nhead_combo = QComboBox()
        self.nhead_combo.addItems(["1", "2", "4", "8"])
        self.nhead_combo.setCurrentIndex(2)
        self.nhead_combo.setToolTip(
            "注意力头数量(1/2/4/8)\n"
            "作用: 多头注意力机制，每个头学习不同子空间的特征\n"
            "取值建议:\n"
            "- 低维输入(d_model<64): 1~2头\n"
            "- 中等维度: 4头\n"
            "- 高维输入(d_model>128): 8头\n"
            "推荐: 4头(平衡特征提取能力)"
        )
        struct_form.addRow("注意力头数:", self.nhead_combo)

        self.seq_len_spin = QSpinBox()
        self.seq_len_spin.setRange(32, 1024)
        self.seq_len_spin.setSingleStep(32)
        self.seq_len_spin.setValue(100)
        self.seq_len_spin.setToolTip(
            "输入时序序列长度\n"
            "作用: 控制输入序列的时间步数量\n"
            "取值建议:\n"
            "- 小样本/噪声大: 64~128\n"
            "- 中等样本: 128~256\n"
            "- 大样本/长时序: 256~512\n"
            "推荐: 100(适配500条电芯小样本)"
        )
        struct_form.addRow("序列长度:", self.seq_len_spin)

        self.pos_encoding_combo = QComboBox()
        self.pos_encoding_combo.addItems(["可学习嵌入(推荐)", "正弦编码"])
        self.pos_encoding_combo.setCurrentIndex(0)
        self.pos_encoding_combo.setToolTip(
            "位置编码类型\n"
            "作用: 为时序数据添加位置信息，让模型知道每个时间步的位置\n"
            "\n"
            "可学习嵌入(推荐):\n"
            "- 模型自己学习位置关系，对时序距离更敏感\n"
            "- 更适合电池充放电这类有明确物理时序的任务\n"
            "- 小样本下表现更优\n"
            "\n"
            "正弦编码(原版):\n"
            "- 固定的正弦/余弦函数编码\n"
            "- 无需学习参数，迁移性好\n"
            "- 适合超长序列或大样本场景"
        )
        struct_form.addRow("位置编码:", self.pos_encoding_combo)

        struct_group.setLayout(struct_form)
        left_layout.addWidget(struct_group)

        train_group = QGroupBox("训练控制")
        train_layout = QVBoxLayout()

        self.output_dir_label = QLabel("输出目录: ./models/")
        self.output_dir_label.setStyleSheet("font-size: 11px; color: #666;")
        train_layout.addWidget(self.output_dir_label)

        self.start_train_btn = QPushButton("开始训练")
        self.start_train_btn.clicked.connect(self._start_training)
        self.start_train_btn.setStyleSheet("background-color: #4caf50; color: white; padding: 10px; font-weight: bold;")
        train_layout.addWidget(self.start_train_btn)

        self.stop_train_btn = QPushButton("停止训练")
        self.stop_train_btn.clicked.connect(self._stop_training)
        self.stop_train_btn.setEnabled(False)
        self.stop_train_btn.setStyleSheet("background-color: #f44336; color: white; padding: 10px;")
        train_layout.addWidget(self.stop_train_btn)

        train_group.setLayout(train_layout)
        left_layout.addWidget(train_group)

        left_layout.addStretch()
        main_layout.addWidget(left_panel)

        right_splitter = QSplitter(Qt.Vertical)

        chart_group = QGroupBox("训练曲线")
        chart_layout = QVBoxLayout()

        self.loss_plot = pg.PlotWidget(title="损失曲线")
        self.loss_plot.showGrid(x=True, y=True, alpha=0.3)
        self.loss_plot.addLegend()
        self.loss_plot.setLabel('left', 'Loss')
        self.loss_plot.setLabel('bottom', 'Epoch')
        self.train_loss_curve = self.loss_plot.plot([], [], name='训练损失',
                                                      pen=pg.mkPen('#1f77b4', width=2))
        self.val_loss_curve = self.loss_plot.plot([], [], name='验证损失',
                                                    pen=pg.mkPen('#ff7f0e', width=2))
        chart_layout.addWidget(self.loss_plot)

        self.metric_plot = pg.PlotWidget(title="指标曲线")
        self.metric_plot.showGrid(x=True, y=True, alpha=0.3)
        self.metric_plot.addLegend()
        self.metric_plot.setLabel('left', 'Metric')
        self.metric_plot.setLabel('bottom', 'Epoch')
        self.train_metric_curve = self.metric_plot.plot([], [], name='训练指标',
                                                         pen=pg.mkPen('#2ca02c', width=2))
        self.val_metric_curve = self.metric_plot.plot([], [], name='验证指标',
                                                        pen=pg.mkPen('#d62728', width=2))
        chart_layout.addWidget(self.metric_plot)

        chart_group.setLayout(chart_layout)
        right_splitter.addWidget(chart_group)

        progress_group = QGroupBox("训练进度")
        progress_layout = QVBoxLayout()

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        progress_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("就绪 - 等待开始训练")
        self.status_label.setStyleSheet("color: #666;")
        progress_layout.addWidget(self.status_label)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setStyleSheet("background-color: #fafafa; font-family: Consolas; font-size: 11px;")
        progress_layout.addWidget(self.log_text)

        progress_group.setLayout(progress_layout)
        right_splitter.addWidget(progress_group)
        right_splitter.setSizes([400, 300])

        main_layout.addWidget(right_splitter, 1)

        self.train_losses = []
        self.val_losses = []
        self.train_metrics = []
        self.val_metrics = []

    def _on_model_changed(self, idx):
        self.current_dataset = None
        self.data_info_label.setText("数据状态: 未生成")
        self.data_info_label.setStyleSheet("color: #f44336;")

    def _generate_dataset(self):
        model_idx = self.model_combo.currentIndex()
        n_samples = self.n_samples_spin.value()
        seed = self.seed_spin.value()
        self.generator = BatteryDataGenerator(seed=seed)

        self.log_text.append("正在生成模拟数据...")

        try:
            seq_len = self.seq_len_spin.value()

            if model_idx == 0:
                self.current_dataset = self.generator.generate_capacity_dataset(
                    n_samples=n_samples, seq_len=seq_len, defect_ratio=0.2
                )
                meta = self.current_dataset["meta"]
                info = f"已生成 {meta['n_samples']} 条样本 (良品:{meta['class_distribution']['良品(A级)']}," \
                       f" 微短路:{meta['class_distribution']['微短路次品']}," \
                       f" 虚焊:{meta['class_distribution']['极耳虚焊次品']}), 序列长度:{seq_len}"

            elif model_idx == 1:
                self.current_dataset = self.generator.generate_hppc_dataset(
                    n_samples=n_samples, seq_len=seq_len
                )
                meta = self.current_dataset["meta"]
                info = f"已生成 {meta['n_samples']} 条HPPC样本, 序列长度:{seq_len}"

            else:
                self.current_dataset = self.generator.generate_anomaly_dataset(
                    n_normal=n_samples, n_anomaly=n_samples // 10, seq_len=seq_len
                )
                meta = self.current_dataset["meta"]
                info = f"已生成 训练:{meta['n_train_normal']} 正常样本, " \
                       f"测试:{meta['n_test_normal']}正常 + {meta['n_test_anomaly']}异常"

            self.data_info_label.setText("数据状态: 已生成 ✓")
            self.data_info_label.setStyleSheet("color: #4caf50;")
            self.log_text.append(f"✓ {info}")

        except Exception as e:
            self.log_text.append(f"✗ 数据生成失败: {str(e)}")
            QMessageBox.critical(self, "错误", f"数据生成失败: {str(e)}")

    def _check_torch_env(self):
        import sys
        import os

        info_lines = []
        info_lines.append(f"Python版本: {sys.version}")
        info_lines.append(f"Python路径: {sys.executable}")
        info_lines.append(f"工作目录: {os.getcwd()}")
        info_lines.append("")
        info_lines.append("PATH环境变量（前10项）:")
        path_items = os.environ.get('PATH', '').split(';')[:10]
        for i, p in enumerate(path_items):
            info_lines.append(f"  {i}: {p}")
        info_lines.append("")
        info_lines.append("sys.path:")
        for i, p in enumerate(sys.path[:10]):
            info_lines.append(f"  {i}: {p}")
        info_lines.append("")

        try:
            import torch
            info_lines.append(f"✓ torch版本: {torch.__version__}")
            info_lines.append(f"  torch路径: {torch.__file__}")
            info_lines.append(f"  CUDA可用: {torch.cuda.is_available()}")
        except Exception as e:
            info_lines.append(f"✗ torch导入失败: {type(e).__name__}: {e}")
            import traceback
            info_lines.append("")
            info_lines.append("完整错误堆栈:")
            info_lines.append(traceback.format_exc())

        info_lines.append("")

        try:
            from training import is_torch_available
            result = is_torch_available()
            info_lines.append(f"is_torch_available(): {result}")
        except Exception as e:
            info_lines.append(f"is_torch_available调用失败: {type(e).__name__}: {e}")

        self.log_text.append("\n" + "=" * 50)
        self.log_text.append("PyTorch环境检测")
        self.log_text.append("=" * 50)
        for line in info_lines:
            self.log_text.append(line)
        self.log_text.append("=" * 50 + "\n")

    def _load_dataset(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "加载数据集", "", "CSV文件 (*.csv);;所有文件 (*.*)"
        )
        if filepath:
            self.log_text.append(f"正在加载CSV: {filepath}")
            try:
                from training.csv_loader import CSVDataLoader
                model_idx = self.model_combo.currentIndex()
                task_types = ["capacity", "hppc", "anomaly"]
                task_type = task_types[model_idx]

                if task_type == 'capacity':
                    self.current_dataset = CSVDataLoader.load_capacity_data(filepath)
                elif task_type == 'hppc':
                    self.current_dataset = CSVDataLoader.load_hppc_data(filepath)
                else:
                    self.current_dataset = CSVDataLoader.load_anomaly_data(filepath)

                meta = self.current_dataset.get("meta", {})
                n_samples = meta.get("n_samples", len(self.current_dataset.get("X", [])))
                seq_len = meta.get("seq_len", "?")

                self.data_info_label.setText(f"数据状态: 已加载 ✓ ({n_samples}条样本)")
                self.data_info_label.setStyleSheet("color: #4caf50;")
                self.log_text.append(f"✓ 加载成功: {n_samples} 条样本, 序列长度={seq_len}")

            except Exception as e:
                self.log_text.append(f"✗ 加载失败: {str(e)}")
                QMessageBox.critical(self, "错误", f"CSV加载失败: {str(e)}")

    def _load_multiple_datasets(self):
        filepaths, _ = QFileDialog.getOpenFileNames(
            self, "选择多个CSV文件", "", "CSV文件 (*.csv);;所有文件 (*.*)"
        )
        if filepaths:
            self.log_text.append(f"正在加载 {len(filepaths)} 个CSV文件...")
            for fp in filepaths:
                self.log_text.append(f"  - {fp}")
            try:
                from training.csv_loader import CSVDataLoader
                model_idx = self.model_combo.currentIndex()
                task_types = ["capacity", "hppc", "anomaly"]
                task_type = task_types[model_idx]

                self.current_dataset = CSVDataLoader.load_multiple_csv(filepaths, task=task_type)

                meta = self.current_dataset.get("meta", {})
                n_samples = meta.get("n_samples", len(self.current_dataset.get("X", [])))
                seq_len = meta.get("seq_len", "?")

                self.data_info_label.setText(f"数据状态: 已加载 ✓ ({n_samples}条样本, {len(filepaths)}个文件)")
                self.data_info_label.setStyleSheet("color: #4caf50;")
                self.log_text.append(f"✓ 加载成功: 共 {n_samples} 条样本, 序列长度={seq_len}")

            except Exception as e:
                self.log_text.append(f"✗ 加载失败: {str(e)}")
                QMessageBox.critical(self, "错误", f"多CSV加载失败: {str(e)}")

    def _generate_sample_csv(self):
        model_idx = self.model_combo.currentIndex()
        task_types = ["capacity", "hppc", "anomaly"]
        task_type = task_types[model_idx]

        output_dir = QFileDialog.getExistingDirectory(self, "选择保存目录", "")
        if not output_dir:
            return

        try:
            from training.csv_loader import CSVDataLoader
            filepath = CSVDataLoader.save_sample_csv(output_dir, task=task_type, n_samples=10)
            self.log_text.append(f"✓ 示例CSV已生成: {filepath}")
            QMessageBox.information(self, "成功", f"示例CSV已生成:\n{filepath}\n\n请按照此格式准备你的训练数据。")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"生成失败: {str(e)}")

    def _start_training(self):
        if not is_torch_available():
            import traceback
            try:
                import torch
            except Exception as e:
                error_detail = f"{type(e).__name__}: {e}"
            else:
                error_detail = "未知错误"
            
            QMessageBox.warning(self, "提示",
                                f"未检测到PyTorch，无法进行模型训练。\n\n"
                                f"错误详情: {error_detail}\n\n"
                                f"请安装PyTorch: pip install torch\n\n"
                                f"当前可使用数据生成功能生成模拟数据。")
            return

        if self.current_dataset is None:
            QMessageBox.warning(self, "警告", "请先生成或加载训练数据！")
            return

        model_idx = self.model_combo.currentIndex()
        task_types = ["capacity", "hppc", "anomaly"]
        task_type = task_types[model_idx]

        config = TrainConfig()
        config.epochs = self.epochs_spin.value()
        config.batch_size = self.batch_spin.value()
        config.lr = self.lr_spin.value()
        config.dropout = self.dropout_spin.value()
        config.num_layers = int(self.num_layers_combo.currentText())
        config.nhead = int(self.nhead_combo.currentText())
        config.seq_len = self.seq_len_spin.value()
        pos_idx = self.pos_encoding_combo.currentIndex()
        config.pos_encoding_type = 'learnable' if pos_idx == 0 else 'sinusoidal'

        output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
        os.makedirs(output_dir, exist_ok=True)

        self.train_losses = []
        self.val_losses = []
        self.train_metrics = []
        self.val_metrics = []
        self.progress_bar.setValue(0)
        self.log_text.clear()
        self.log_text.append("=" * 60)
        self.log_text.append(f"开始训练: {self.model_combo.currentText()}")
        self.log_text.append("-" * 60)
        self.log_text.append("【训练参数】")
        self.log_text.append(f"  训练轮次(Epochs): {config.epochs}")
        self.log_text.append(f"  批次大小(Batch): {config.batch_size}")
        self.log_text.append(f"  学习率(LR): {config.lr}")
        self.log_text.append("-" * 60)
        self.log_text.append("【模型结构参数】")
        self.log_text.append(f"  Dropout概率: {config.dropout}")
        self.log_text.append(f"  Transformer编码器层数: {config.num_layers}")
        self.log_text.append(f"  注意力头数量: {config.nhead}")
        self.log_text.append(f"  输入序列长度: {config.seq_len}")
        self.log_text.append(f"  位置编码类型: {'可学习嵌入' if config.pos_encoding_type == 'learnable' else '正弦编码'}")
        self.log_text.append("=" * 60)

        self.training_worker = TrainingWorker(task_type, self.current_dataset, config, output_dir)
        self.training_worker.progress.connect(self._on_training_progress)
        self.training_worker.finished.connect(self._on_training_finished)
        self.training_worker.log.connect(self._on_training_log)
        self.training_worker.start()

        self.start_train_btn.setEnabled(False)
        self.stop_train_btn.setEnabled(True)
        self.generate_btn.setEnabled(False)
        self.status_label.setText("训练中...")

    def _stop_training(self):
        if self.training_worker:
            self.training_worker.terminate()
            self.training_worker.wait()
            self._reset_train_buttons()
            self.status_label.setText("训练已停止")
            self.log_text.append("训练已手动停止")

    def _on_training_progress(self, epoch, total, train_loss, val_loss, train_metric, val_metric):
        progress = int(epoch / total * 100)
        self.progress_bar.setValue(progress)
        self.status_label.setText(f"训练中... Epoch {epoch}/{total}")

        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.train_metrics.append(train_metric)
        self.val_metrics.append(val_metric)

        epochs = list(range(1, len(self.train_losses) + 1))
        self.train_loss_curve.setData(epochs, self.train_losses)
        self.val_loss_curve.setData(epochs, self.val_losses)
        self.train_metric_curve.setData(epochs, self.train_metrics)
        self.val_metric_curve.setData(epochs, self.val_metrics)

    def _on_training_log(self, msg: str):
        self.log_text.append(msg)
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )

    def _on_training_finished(self, result: dict):
        self.progress_bar.setValue(100)
        self.status_label.setText("训练完成 ✓")
        self._reset_train_buttons()

        self.log_text.append("")
        self.log_text.append("=" * 50)
        self.log_text.append("训练完成！")
        self.log_text.append(f"模型文件: {result.get('model_path', '')}")
        self.log_text.append(f"ONNX文件: {result.get('onnx_path', '')}")
        if 'threshold' in result:
            self.log_text.append(f"异常阈值: {result['threshold']:.6f}")
        self.log_text.append("=" * 50)

        QMessageBox.information(self, "训练完成",
                                f"模型训练完成！\n\n模型保存在: {result.get('model_path', '')}\n"
                                f"ONNX模型: {result.get('onnx_path', '')}")

    def _reset_train_buttons(self):
        self.start_train_btn.setEnabled(True)
        self.stop_train_btn.setEnabled(False)
        self.generate_btn.setEnabled(True)
