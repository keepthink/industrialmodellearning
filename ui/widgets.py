from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                             QPushButton, QGroupBox, QGridLayout)
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont, QColor


class ChannelStatusPanel(QWidget):
    channel_clicked = pyqtSignal(int)

    def __init__(self, num_channels: int = 8, parent=None):
        super().__init__(parent)
        self.num_channels = num_channels
        self.channel_buttons = {}
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        title = QLabel("通道状态")
        title.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(title)

        grid = QGridLayout()
        grid.setSpacing(4)

        for i in range(self.num_channels):
            btn = QPushButton(f"CH{i+1:02d}")
            btn.setFixedHeight(30)
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked, ch=i: self._on_channel_clicked(ch))
            self._set_channel_style(btn, "idle")
            self.channel_buttons[i] = btn
            row = i // 4
            col = i % 4
            grid.addWidget(btn, row, col)

        layout.addLayout(grid)
        layout.addStretch()

    def _on_channel_clicked(self, channel_id: int):
        for ch_id, btn in self.channel_buttons.items():
            if ch_id != channel_id:
                btn.setChecked(False)
        self.channel_clicked.emit(channel_id)

    def _set_channel_style(self, btn: QPushButton, state: str):
        styles = {
            "idle": "background-color: #e0e0e0; color: #333; border: 1px solid #bbb; border-radius: 4px;",
            "running": "background-color: #4caf50; color: white; border: 1px solid #388e3c; border-radius: 4px;",
            "warning": "background-color: #ff9800; color: white; border: 1px solid #f57c00; border-radius: 4px;",
            "error": "background-color: #f44336; color: white; border: 1px solid #d32f2f; border-radius: 4px;",
        }
        btn.setStyleSheet(styles.get(state, styles["idle"]))

    def update_channel_state(self, channel_id: int, state: str):
        if channel_id in self.channel_buttons:
            self._set_channel_style(self.channel_buttons[channel_id], state)

    def update_all_states(self, states: dict):
        for ch_id, state in states.items():
            self.update_channel_state(ch_id, state)


class DeviceControlPanel(QWidget):
    connect_clicked = pyqtSignal()
    disconnect_clicked = pyqtSignal()
    start_all_clicked = pyqtSignal()
    stop_all_clicked = pyqtSignal()
    mode_changed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._connected = False
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        group = QGroupBox("设备控制")
        group_layout = QVBoxLayout()

        self.status_label = QLabel("设备状态: 未连接")
        self.status_label.setStyleSheet("color: #f44336; font-weight: bold;")
        group_layout.addWidget(self.status_label)

        btn_layout1 = QHBoxLayout()
        self.connect_btn = QPushButton("连接设备")
        self.connect_btn.clicked.connect(self._on_connect_clicked)
        self.connect_btn.setStyleSheet("background-color: #2196f3; color: white; padding: 6px;")
        btn_layout1.addWidget(self.connect_btn)

        self.disconnect_btn = QPushButton("断开连接")
        self.disconnect_btn.clicked.connect(self._on_disconnect_clicked)
        self.disconnect_btn.setEnabled(False)
        self.disconnect_btn.setStyleSheet("padding: 6px;")
        btn_layout1.addWidget(self.disconnect_btn)
        group_layout.addLayout(btn_layout1)

        btn_layout2 = QHBoxLayout()
        self.start_btn = QPushButton("启动全部")
        self.start_btn.clicked.connect(self._on_start_all)
        self.start_btn.setEnabled(False)
        self.start_btn.setStyleSheet("background-color: #4caf50; color: white; padding: 6px;")
        btn_layout2.addWidget(self.start_btn)

        self.stop_btn = QPushButton("停止全部")
        self.stop_btn.clicked.connect(self._on_stop_all)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet("background-color: #f44336; color: white; padding: 6px;")
        btn_layout2.addWidget(self.stop_btn)
        group_layout.addLayout(btn_layout2)

        group.setLayout(group_layout)
        layout.addWidget(group)
        layout.addStretch()

    def _on_connect_clicked(self):
        self.connect_clicked.emit()

    def _on_disconnect_clicked(self):
        self.disconnect_clicked.emit()

    def _on_start_all(self):
        self.start_all_clicked.emit()

    def _on_stop_all(self):
        self.stop_all_clicked.emit()

    def set_connected(self, connected: bool):
        self._connected = connected
        if connected:
            self.status_label.setText("设备状态: 已连接")
            self.status_label.setStyleSheet("color: #4caf50; font-weight: bold;")
            self.connect_btn.setEnabled(False)
            self.disconnect_btn.setEnabled(True)
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(True)
        else:
            self.status_label.setText("设备状态: 未连接")
            self.status_label.setStyleSheet("color: #f44336; font-weight: bold;")
            self.connect_btn.setEnabled(True)
            self.disconnect_btn.setEnabled(False)
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(False)


class AIModelStatusPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        group = QGroupBox("AI 模型状态")
        group_layout = QVBoxLayout()

        self.model_labels = {}

        row = QHBoxLayout()
        label = QLabel("统一Transformer模型")
        status = QLabel("● 未加载")
        status.setStyleSheet("color: #9e9e9e;")
        row.addWidget(label, 1)
        row.addWidget(status)
        group_layout.addLayout(row)
        self.model_labels["unified_transformer"] = status

        task_labels = ["容量预测", "HPPC解析", "异常检测"]
        for task in task_labels:
            row = QHBoxLayout()
            label = QLabel(f"  └─ {task}")
            label.setStyleSheet("font-size: 11px; color: #666;")
            row.addWidget(label)
            group_layout.addLayout(row)

        group.setLayout(group_layout)
        layout.addWidget(group)
        layout.addStretch()

    def set_model_loaded(self, model_id: str, loaded: bool):
        if model_id in self.model_labels:
            if loaded:
                self.model_labels[model_id].setText("● 已加载")
                self.model_labels[model_id].setStyleSheet("color: #4caf50;")
            else:
                self.model_labels[model_id].setText("● 未加载")
                self.model_labels[model_id].setStyleSheet("color: #9e9e9e;")
