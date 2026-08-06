import numpy as np
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                             QTableWidget, QTableWidgetItem, QHeaderView, QGroupBox,
                             QLabel, QSplitter)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal

from ui.charts import MultiChannelChart
from ui.widgets import ChannelStatusPanel
from core.data_processor import TimeSeriesProcessor
from utils.report_exporter import ReportExporter, logger
from ai_models import ModelManager


class ProductionWorkbench(QWidget):
    export_clicked = pyqtSignal()

    def __init__(self, model_manager: ModelManager, device, parent=None):
        super().__init__(parent)
        self.model_manager = model_manager
        self.device = device
        self.data_processor = TimeSeriesProcessor()
        self.results = {}
        self._setup_ui()
        self._setup_timer()

    def _setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(5, 5, 5, 5)

        left_panel = QVBoxLayout()
        left_panel.setSpacing(8)

        self.channel_panel = ChannelStatusPanel(num_channels=8)
        self.channel_panel.channel_clicked.connect(self._on_channel_clicked)
        left_panel.addWidget(self.channel_panel)

        control_group = QGroupBox("AI 分析控制")
        control_layout = QVBoxLayout()

        self.predict_btn = QPushButton("执行容量预测（单通道）")
        self.predict_btn.clicked.connect(self._run_single_prediction)
        self.predict_btn.setStyleSheet("background-color: #9c27b0; color: white; padding: 8px;")
        control_layout.addWidget(self.predict_btn)

        self.batch_predict_btn = QPushButton("批量预测全部通道")
        self.batch_predict_btn.clicked.connect(self._run_batch_prediction)
        self.batch_predict_btn.setStyleSheet("background-color: #673ab7; color: white; padding: 8px;")
        control_layout.addWidget(self.batch_predict_btn)

        self.export_btn = QPushButton("导出分容报表")
        self.export_btn.clicked.connect(self._export_report)
        self.export_btn.setStyleSheet("padding: 8px;")
        control_layout.addWidget(self.export_btn)

        control_group.setLayout(control_layout)
        left_panel.addWidget(control_group)

        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        left_widget.setFixedWidth(280)
        main_layout.addWidget(left_widget)

        splitter = QSplitter(Qt.Vertical)

        self.chart = MultiChannelChart(num_channels=8)
        self.chart.channel_selected.connect(self._on_channel_selected)
        splitter.addWidget(self.chart)

        result_group = QGroupBox("预测结果详情")
        result_layout = QVBoxLayout()

        self.result_table = QTableWidget()
        self.result_table.setColumnCount(7)
        self.result_table.setHorizontalHeaderLabels([
            "通道", "预测容量(Ah)", "DCR(Ω)", "SOH(%)", "缺陷类型", "良品率", "状态"
        ])
        self.result_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        result_layout.addWidget(self.result_table)

        result_group.setLayout(result_layout)
        splitter.addWidget(result_group)
        splitter.setSizes([500, 300])

        main_layout.addWidget(splitter, 1)

        self._init_result_table()

    def _setup_timer(self):
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self._update_data)
        self.update_timer.start(500)

    def _init_result_table(self):
        self.result_table.setRowCount(8)
        for i in range(8):
            self.result_table.setItem(i, 0, QTableWidgetItem(f"通道 {i+1:02d}"))
            for j in range(1, 7):
                self.result_table.setItem(i, j, QTableWidgetItem("-"))

    def _on_channel_clicked(self, channel_id: int):
        self.chart.channel_combo.setCurrentIndex(channel_id)

    def _on_channel_selected(self, channel_id: int):
        ch_data = self.device.get_channel_data(channel_id)
        if ch_data:
            t, i, v, temp = ch_data.get_recent_data(500)
            if len(t) > 0:
                self.chart.set_full_data(t, v, i, temp)

    def _update_data(self):
        if not self.device.is_connected():
            return

        statuses = self.device.get_all_channels_status()
        for ch_id, status in statuses.items():
            state = "running" if status["running"] else "idle"
            self.channel_panel.update_channel_state(ch_id, state)
            if status["running"]:
                self.chart.update_channel_data(
                    ch_id, status["time"], status["voltage"],
                    status["current"], status["temperature"]
                )

    def _run_single_prediction(self):
        channel_id = self.chart.current_channel
        ch_data = self.device.get_channel_data(channel_id)
        if not ch_data:
            return

        t, i, v, temp = ch_data.get_recent_data(256)
        if len(t) < 128:
            logger.warning(f"通道{channel_id}数据不足，无法预测")
            return

        model = self.model_manager.get_model("unified_transformer")
        if not model or not model.is_loaded:
            self.model_manager.load_model("unified_transformer")
            model = self.model_manager.get_model("unified_transformer")

        input_tensor = self.data_processor.prepare_input_tensor(i, v, temp, target_len=128)
        result = model.predict(input_tensor, task_type='capacity')
        self.results[channel_id] = result

        self._update_result_row(channel_id, result)
        logger.info(f"通道{channel_id}容量预测完成")

    def _run_batch_prediction(self):
        for ch_id in range(8):
            ch_data = self.device.get_channel_data(ch_id)
            if not ch_data:
                continue

            t, i, v, temp = ch_data.get_recent_data(256)
            if len(t) < 128:
                continue

            model = self.model_manager.get_model("unified_transformer")
            if not model or not model.is_loaded:
                continue

            input_tensor = self.data_processor.prepare_input_tensor(i, v, temp, target_len=128)
            result = model.predict(input_tensor, task_type='capacity')
            self.results[ch_id] = result
            self._update_result_row(ch_id, result)

        logger.info("批量预测完成")

    def _update_result_row(self, channel_id: int, result: dict):
        row = channel_id
        cap = result["capacity"][0] if isinstance(result["capacity"], list) else result["capacity"]
        dcr = result["dcr"][0] if isinstance(result["dcr"], list) else result["dcr"]
        soh = result["soh"][0] if isinstance(result["soh"], list) else result["soh"]
        defect = result["defect_label"][0] if isinstance(result["defect_label"], list) else result["defect_label"]
        probs = result["class_probabilities"][0] if isinstance(result["class_probabilities"], list) else result["class_probabilities"]
        good_prob = probs[0] * 100

        self.result_table.setItem(row, 1, QTableWidgetItem(f"{cap:.3f}"))
        self.result_table.setItem(row, 2, QTableWidgetItem(f"{dcr:.5f}"))
        self.result_table.setItem(row, 3, QTableWidgetItem(f"{soh*100:.1f}"))
        self.result_table.setItem(row, 4, QTableWidgetItem(defect))
        self.result_table.setItem(row, 5, QTableWidgetItem(f"{good_prob:.1f}%"))

        cls = result["defect_class"][0] if isinstance(result["defect_class"], list) else result["defect_class"]
        status_text = "✓ 良品" if cls == 0 else "✗ 次品"
        status_item = QTableWidgetItem(status_text)
        if cls == 0:
            status_item.setForeground(Qt.darkGreen)
        else:
            status_item.setForeground(Qt.red)
        self.result_table.setItem(row, 6, status_item)

        state = "running" if cls == 0 else "error"
        self.channel_panel.update_channel_state(channel_id, state)

    def _export_report(self):
        from PyQt5.QtWidgets import QFileDialog
        filepath, _ = QFileDialog.getSaveFileName(
            self, "导出分容报表", "capacity_report.xlsx", "Excel文件 (*.xlsx)"
        )
        if not filepath:
            return

        results_list = []
        channel_ids = []
        for ch_id in sorted(self.results.keys()):
            results_list.append(self.results[ch_id])
            channel_ids.append(ch_id)

        if results_list:
            ReportExporter.export_capacity_report(filepath, results_list, channel_ids)

    def set_device(self, device):
        self.device = device
