import numpy as np
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                             QTableWidget, QTableWidgetItem, QHeaderView, QGroupBox,
                             QLabel, QSplitter, QCheckBox, QDoubleSpinBox)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal

from ui.charts import HPPCPulseChart, AnomalyChart, MultiChannelChart
from ui.widgets import ChannelStatusPanel
from core.data_processor import TimeSeriesProcessor
from utils.report_exporter import ReportExporter, logger
from ai_models import ModelManager


class LabWorkbench(QWidget):
    def __init__(self, model_manager: ModelManager, device, parent=None):
        super().__init__(parent)
        self.model_manager = model_manager
        self.device = device
        self.data_processor = TimeSeriesProcessor()
        self.hppc_results = {}
        self.anomaly_log = []
        self.cycle_count = 0
        self.auto_stop_enabled = True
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

        hppc_group = QGroupBox("HPPC 脉冲解析")
        hppc_layout = QVBoxLayout()

        self.parse_hppc_btn = QPushButton("解析当前通道HPPC")
        self.parse_hppc_btn.clicked.connect(self._parse_hppc)
        self.parse_hppc_btn.setStyleSheet("background-color: #ff9800; color: white; padding: 8px;")
        hppc_layout.addWidget(self.parse_hppc_btn)

        self.export_hppc_btn = QPushButton("导出HPPC报表")
        self.export_hppc_btn.clicked.connect(self._export_hppc_report)
        self.export_hppc_btn.setStyleSheet("padding: 8px;")
        hppc_layout.addWidget(self.export_hppc_btn)

        hppc_group.setLayout(hppc_layout)
        left_panel.addWidget(hppc_group)

        anomaly_group = QGroupBox("老化异常预警")
        anomaly_layout = QVBoxLayout()

        auto_stop_row = QHBoxLayout()
        auto_stop_row.addWidget(QLabel("自动停机:"))
        self.auto_stop_check = QCheckBox()
        self.auto_stop_check.setChecked(True)
        self.auto_stop_check.stateChanged.connect(self._on_auto_stop_changed)
        auto_stop_row.addWidget(self.auto_stop_check)
        auto_stop_row.addStretch()
        anomaly_layout.addLayout(auto_stop_row)

        thresh_row = QHBoxLayout()
        thresh_row.addWidget(QLabel("报警阈值:"))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.01, 1.0)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setValue(0.15)
        self.threshold_spin.valueChanged.connect(self._on_threshold_changed)
        thresh_row.addWidget(self.threshold_spin)
        anomaly_layout.addLayout(thresh_row)

        self.detect_anomaly_btn = QPushButton("执行异常检测")
        self.detect_anomaly_btn.clicked.connect(self._detect_anomaly)
        self.detect_anomaly_btn.setStyleSheet("background-color: #f44336; color: white; padding: 8px;")
        anomaly_layout.addWidget(self.detect_anomaly_btn)

        self.export_anomaly_btn = QPushButton("导出异常记录")
        self.export_anomaly_btn.clicked.connect(self._export_anomaly_report)
        self.export_anomaly_btn.setStyleSheet("padding: 8px;")
        anomaly_layout.addWidget(self.export_anomaly_btn)

        anomaly_group.setLayout(anomaly_layout)
        left_panel.addWidget(anomaly_group)

        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        left_widget.setFixedWidth(280)
        main_layout.addWidget(left_widget)

        splitter = QSplitter(Qt.Vertical)

        top_splitter = QSplitter(Qt.Horizontal)

        self.chart = MultiChannelChart(num_channels=8)
        self.chart.channel_selected.connect(self._on_channel_selected)
        top_splitter.addWidget(self.chart)

        self.hppc_chart = HPPCPulseChart()
        top_splitter.addWidget(self.hppc_chart)
        top_splitter.setSizes([500, 500])

        splitter.addWidget(top_splitter)

        bottom_splitter = QSplitter(Qt.Horizontal)

        hppc_result_group = QGroupBox("HPPC脉冲解析结果")
        hppc_result_layout = QVBoxLayout()
        self.hppc_table = QTableWidget()
        self.hppc_table.setColumnCount(5)
        self.hppc_table.setHorizontalHeaderLabels(["脉冲#", "起点", "终点", "DCR(Ω)", "峰值功率(W)"])
        self.hppc_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        hppc_result_layout.addWidget(self.hppc_table)
        hppc_result_group.setLayout(hppc_result_layout)
        bottom_splitter.addWidget(hppc_result_group)

        self.anomaly_chart = AnomalyChart()
        bottom_splitter.addWidget(self.anomaly_chart)
        bottom_splitter.setSizes([500, 500])

        splitter.addWidget(bottom_splitter)
        splitter.setSizes([500, 300])

        main_layout.addWidget(splitter, 1)

    def _setup_timer(self):
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self._update_data)
        self.update_timer.start(500)

    def _on_channel_clicked(self, channel_id: int):
        self.chart.channel_combo.setCurrentIndex(channel_id)

    def _on_channel_selected(self, channel_id: int):
        ch_data = self.device.get_channel_data(channel_id)
        if ch_data:
            t, i, v, temp = ch_data.get_recent_data(512)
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

    def _parse_hppc(self):
        channel_id = self.chart.current_channel
        ch_data = self.device.get_channel_data(channel_id)
        if not ch_data:
            return

        t, i, v, temp = ch_data.get_recent_data(512)
        if len(t) < 200:
            logger.warning(f"通道{channel_id}数据不足，无法解析HPPC")
            return

        model = self.model_manager.get_model("unified_transformer")
        if not model or not model.is_loaded:
            self.model_manager.load_model("unified_transformer")
            model = self.model_manager.get_model("unified_transformer")

        input_tensor = self.data_processor.prepare_input_tensor(i, v, temp, target_len=512)
        result = model.predict(input_tensor, task_type='hppc')
        self.hppc_results[channel_id] = result

        intervals = result["pulse_intervals"][0]
        self.hppc_chart.update_data(np.arange(len(v)), v, intervals)
        self._update_hppc_table(result)
        logger.info(f"通道{channel_id} HPPC解析完成，检测到{len(intervals)}个脉冲")

    def _update_hppc_table(self, result: dict):
        intervals = result["pulse_intervals"][0]
        dcrs = result["dcr_values"][0]
        pps = result["peak_power"][0]

        self.hppc_table.setRowCount(len(intervals))
        for idx, (start, end) in enumerate(intervals):
            self.hppc_table.setItem(idx, 0, QTableWidgetItem(str(idx + 1)))
            self.hppc_table.setItem(idx, 1, QTableWidgetItem(str(start)))
            self.hppc_table.setItem(idx, 2, QTableWidgetItem(str(end)))
            dcr_val = dcrs[idx] if idx < len(dcrs) else 0
            self.hppc_table.setItem(idx, 3, QTableWidgetItem(f"{dcr_val:.5f}"))
            pp_val = pps[idx] if idx < len(pps) else 0
            self.hppc_table.setItem(idx, 4, QTableWidgetItem(f"{pp_val:.3f}"))

    def _detect_anomaly(self):
        channel_id = self.chart.current_channel
        ch_data = self.device.get_channel_data(channel_id)
        if not ch_data:
            return

        t, i, v, temp = ch_data.get_recent_data(512)
        if len(t) < 256:
            logger.warning(f"通道{channel_id}数据不足，无法检测异常")
            return

        model = self.model_manager.get_model("unified_transformer")
        if not model or not model.is_loaded:
            self.model_manager.load_model("unified_transformer")
            model = self.model_manager.get_model("unified_transformer")

        input_tensor = self.data_processor.prepare_input_tensor(i, v, temp, target_len=256)
        result = model.predict(input_tensor, task_type='anomaly')

        self.cycle_count += 1
        error = result["reconstruction_error"][0]
        is_anomaly = result["is_anomaly"][0]
        self.anomaly_chart.add_error_point(self.cycle_count, error)

        if is_anomaly:
            self.channel_panel.update_channel_state(channel_id, "error")
            self.anomaly_log.append({
                "通道": channel_id + 1,
                "循环次数": self.cycle_count,
                "重构误差": round(error, 4),
                "异常分数": round(result["anomaly_score"][0], 2),
                "状态": "异常",
                "处理": "自动停机" if self.auto_stop_enabled else "仅预警"
            })
            logger.warning(f"通道{channel_id}检测到异常！误差: {error:.4f}")

            if self.auto_stop_enabled:
                self.device.stop_channel(channel_id)
                logger.info(f"通道{channel_id}已自动停机")
        else:
            logger.info(f"通道{channel_id}正常，误差: {error:.4f}")

    def _on_auto_stop_changed(self, state: int):
        self.auto_stop_enabled = (state == Qt.Checked)

    def _on_threshold_changed(self, value: float):
        self.anomaly_chart.set_threshold(value)
        model = self.model_manager.get_model("unified_transformer")
        if model:
            model.threshold = value

    def _export_hppc_report(self):
        from PyQt5.QtWidgets import QFileDialog
        filepath, _ = QFileDialog.getSaveFileName(
            self, "导出HPPC报表", "hppc_report.xlsx", "Excel文件 (*.xlsx)"
        )
        if not filepath or not self.hppc_results:
            return

        first_key = list(self.hppc_results.keys())[0]
        result = self.hppc_results[first_key]
        ReportExporter.export_hppc_report(
            filepath,
            result["pulse_intervals"],
            result["dcr_values"],
            result["polarization_voltage"],
            result["peak_power"]
        )

    def _export_anomaly_report(self):
        from PyQt5.QtWidgets import QFileDialog
        filepath, _ = QFileDialog.getSaveFileName(
            self, "导出异常记录", "anomaly_report.xlsx", "Excel文件 (*.xlsx)"
        )
        if not filepath or not self.anomaly_log:
            return

        ReportExporter.export_anomaly_report(filepath, self.anomaly_log)

    def set_device(self, device):
        self.device = device
