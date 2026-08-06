import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QCheckBox
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor


pg.setConfigOptions(antialias=True, background='w', foreground='k')


class RealTimeChart(QWidget):
    def __init__(self, title: str = "实时曲线", parent=None):
        super().__init__(parent)
        self.title = title
        self._max_points = 1000
        self._curves = {}
        self._data_x = {}
        self._data_y = {}

        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        title_label = QLabel(self.title)
        title_label.setStyleSheet("font-size: 12px; font-weight: bold; color: #333;")
        layout.addWidget(title_label)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.addLegend()
        layout.addWidget(self.plot_widget, 1)

    def add_curve(self, name: str, color: str = '#1f77b4', width: int = 1):
        if name in self._curves:
            return
        pen = pg.mkPen(color=QColor(color), width=width)
        curve = self.plot_widget.plot([], [], name=name, pen=pen)
        self._curves[name] = curve
        self._data_x[name] = []
        self._data_y[name] = []

    def update_data(self, name: str, x: float, y: float):
        if name not in self._curves:
            self.add_curve(name)

        self._data_x[name].append(x)
        self._data_y[name].append(y)

        if len(self._data_x[name]) > self._max_points:
            self._data_x[name] = self._data_x[name][-self._max_points:]
            self._data_y[name] = self._data_y[name][-self._max_points:]

        self._curves[name].setData(self._data_x[name], self._data_y[name])

    def update_data_array(self, name: str, x_data: np.ndarray, y_data: np.ndarray):
        if name not in self._curves:
            self.add_curve(name)

        self._data_x[name] = x_data.tolist()
        self._data_y[name] = y_data.tolist()
        self._curves[name].setData(self._data_x[name], self._data_y[name])

    def clear(self):
        for name in self._curves:
            self._data_x[name] = []
            self._data_y[name] = []
            self._curves[name].setData([], [])

    def set_y_label(self, label: str, units: str = ""):
        self.plot_widget.setLabel('left', label, units=units)

    def set_x_label(self, label: str, units: str = ""):
        self.plot_widget.setLabel('bottom', label, units=units)

    def set_max_points(self, n: int):
        self._max_points = n


class MultiChannelChart(QWidget):
    channel_selected = pyqtSignal(int)

    def __init__(self, num_channels: int = 8, parent=None):
        super().__init__(parent)
        self.num_channels = num_channels
        self.current_channel = 0
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        ctrl_layout = QHBoxLayout()
        ctrl_layout.addWidget(QLabel("通道选择:"))
        self.channel_combo = QComboBox()
        for i in range(self.num_channels):
            self.channel_combo.addItem(f"通道 {i + 1:02d}")
        self.channel_combo.currentIndexChanged.connect(self._on_channel_changed)
        ctrl_layout.addWidget(self.channel_combo)
        ctrl_layout.addStretch()
        layout.addLayout(ctrl_layout)

        self.voltage_chart = RealTimeChart("电压曲线")
        self.voltage_chart.set_y_label("电压", "V")
        self.voltage_chart.set_x_label("时间", "s")
        self.voltage_chart.add_curve("电压", "#d62728", 2)
        layout.addWidget(self.voltage_chart, 1)

        self.current_chart = RealTimeChart("电流曲线")
        self.current_chart.set_y_label("电流", "A")
        self.current_chart.set_x_label("时间", "s")
        self.current_chart.add_curve("电流", "#1f77b4", 2)
        layout.addWidget(self.current_chart, 1)

        self.temp_chart = RealTimeChart("温度曲线")
        self.temp_chart.set_y_label("温度", "°C")
        self.temp_chart.set_x_label("时间", "s")
        self.temp_chart.add_curve("温度", "#2ca02c", 2)
        layout.addWidget(self.temp_chart, 1)

    def _on_channel_changed(self, idx: int):
        self.current_channel = idx
        self.channel_selected.emit(idx)
        self.clear_all()

    def update_channel_data(self, channel_id: int, time_val: float, voltage: float,
                            current: float, temperature: float):
        if channel_id != self.current_channel:
            return

        self.voltage_chart.update_data("电压", time_val, voltage)
        self.current_chart.update_data("电流", time_val, current)
        self.temp_chart.update_data("温度", time_val, temperature)

    def set_full_data(self, time_data: np.ndarray, voltage_data: np.ndarray,
                      current_data: np.ndarray, temp_data: np.ndarray):
        self.voltage_chart.update_data_array("电压", time_data, voltage_data)
        self.current_chart.update_data_array("电流", time_data, current_data)
        self.temp_chart.update_data_array("温度", time_data, temp_data)

    def clear_all(self):
        self.voltage_chart.clear()
        self.current_chart.clear()
        self.temp_chart.clear()


class HPPCPulseChart(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        self.plot_widget = pg.PlotWidget(title="HPPC脉冲识别结果")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.addLegend()
        self.plot_widget.setLabel('left', '电压', units='V')
        self.plot_widget.setLabel('bottom', '采样点')
        layout.addWidget(self.plot_widget, 1)

        self.voltage_curve = self.plot_widget.plot([], [], name="电压",
                                                    pen=pg.mkPen('#d62728', width=2))
        self.pulse_region = pg.LinearRegionItem([0, 0], brush=pg.mkBrush(255, 200, 0, 80),
                                                 movable=False)
        self.plot_widget.addItem(self.pulse_region)

    def update_data(self, time_data: np.ndarray, voltage_data: np.ndarray,
                    pulse_intervals: list = None):
        self.voltage_curve.setData(time_data, voltage_data)

        if pulse_intervals and len(pulse_intervals) > 0:
            self.plot_widget.removeItem(self.pulse_region)
            for start, end in pulse_intervals[:5]:
                region = pg.LinearRegionItem([start, end],
                                              brush=pg.mkBrush(255, 200, 0, 80),
                                              movable=False)
                self.plot_widget.addItem(region)

    def clear(self):
        self.voltage_curve.setData([], [])


class AnomalyChart(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._threshold = 0.15
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        self.error_chart = pg.PlotWidget(title="重构误差监控")
        self.error_chart.showGrid(x=True, y=True, alpha=0.3)
        self.error_chart.setLabel('left', 'MSE误差')
        self.error_chart.setLabel('bottom', '循环次数')
        layout.addWidget(self.error_chart)

        self.error_curve = self.error_chart.plot([], [], pen=pg.mkPen('#1f77b4', width=2),
                                                  symbol='o', symbolSize=5)
        self.threshold_line = pg.InfiniteLine(pos=self._threshold, angle=0,
                                              pen=pg.mkPen('#d62728', width=2, style=Qt.DashLine))
        self.error_chart.addItem(self.threshold_line)

        self.error_history_x = []
        self.error_history_y = []

    def add_error_point(self, cycle: int, error: float):
        self.error_history_x.append(cycle)
        self.error_history_y.append(error)
        if len(self.error_history_x) > 100:
            self.error_history_x = self.error_history_x[-100:]
            self.error_history_y = self.error_history_y[-100:]
        self.error_curve.setData(self.error_history_x, self.error_history_y)

    def set_threshold(self, threshold: float):
        self._threshold = threshold
        self.threshold_line.setPos(threshold)

    def clear(self):
        self.error_history_x = []
        self.error_history_y = []
        self.error_curve.setData([], [])
