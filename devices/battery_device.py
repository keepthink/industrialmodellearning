import numpy as np
import time
from typing import Dict, List, Tuple, Optional, Callable
from PyQt5.QtCore import QThread, pyqtSignal, QMutex, QMutexLocker


class ChannelData:
    def __init__(self, channel_id: int):
        self.channel_id = channel_id
        self.is_running = False
        self.current = 0.0
        self.voltage = 3.2
        self.temperature = 25.0
        self.step_id = 0
        self.capacity = 0.0
        self.cycle_count = 0
        self.time_elapsed = 0.0

        self.current_history: List[float] = []
        self.voltage_history: List[float] = []
        self.temperature_history: List[float] = []
        self.time_history: List[float] = []

        self.max_history_len = 5000

    def update(self, dt: float, mode: str = "cc_charge"):
        if not self.is_running:
            return

        self.time_elapsed += dt

        if mode == "cc_charge":
            self.current = 1.0
            target_voltage = 3.65
            if self.voltage < target_voltage:
                self.voltage += dt * 0.002
                self.voltage = min(self.voltage, target_voltage)
            self.capacity += self.current * dt / 3600.0
        elif mode == "cc_discharge":
            self.current = -1.0
            target_voltage = 2.5
            if self.voltage > target_voltage:
                self.voltage += dt * (-0.002)
                self.voltage = max(self.voltage, target_voltage)
            self.capacity -= abs(self.current) * dt / 3600.0
        elif mode == "rest":
            self.current = 0.0
            self.voltage += (3.2 - self.voltage) * 0.01
        elif mode == "hppc":
            t = self.time_elapsed % 60
            if t < 10:
                self.current = 0.0
            elif t < 20:
                self.current = -5.0
            elif t < 40:
                self.current = 0.0
            elif t < 50:
                self.current = 5.0
            else:
                self.current = 0.0
            self.voltage += self.current * 0.002 * dt
            self.voltage = np.clip(self.voltage, 2.5, 3.65)

        self.temperature += np.random.normal(0, 0.02)
        self.temperature = np.clip(self.temperature, 20, 45)

        self.current_history.append(self.current)
        self.voltage_history.append(self.voltage)
        self.temperature_history.append(self.temperature)
        self.time_history.append(self.time_elapsed)

        if len(self.current_history) > self.max_history_len:
            self.current_history = self.current_history[-self.max_history_len:]
            self.voltage_history = self.voltage_history[-self.max_history_len:]
            self.temperature_history = self.temperature_history[-self.max_history_len:]
            self.time_history = self.time_history[-self.max_history_len:]

    def start(self):
        self.is_running = True

    def stop(self):
        self.is_running = False

    def reset(self):
        self.is_running = False
        self.current = 0.0
        self.voltage = 3.2
        self.temperature = 25.0
        self.capacity = 0.0
        self.cycle_count = 0
        self.time_elapsed = 0.0
        self.current_history.clear()
        self.voltage_history.clear()
        self.temperature_history.clear()
        self.time_history.clear()

    def get_recent_data(self, n_points: int = 512) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = min(n_points, len(self.current_history))
        if n == 0:
            return np.array([]), np.array([]), np.array([]), np.array([])
        t = np.array(self.time_history[-n:])
        i = np.array(self.current_history[-n:])
        v = np.array(self.voltage_history[-n:])
        temp = np.array(self.temperature_history[-n:])
        return t, i, v, temp


class BatteryDeviceSimulator(QThread):
    data_updated = pyqtSignal(int, dict)
    channel_state_changed = pyqtSignal(int, bool)
    device_connected = pyqtSignal(bool)

    def __init__(self, num_channels: int = 8):
        super().__init__()
        self.num_channels = num_channels
        self.channels: Dict[int, ChannelData] = {}
        self.mutex = QMutex()
        self._running = False
        self._connected = False
        self._mode = "cc_charge"
        self._sample_interval = 0.5

        for i in range(num_channels):
            self.channels[i] = ChannelData(i)

    def connect_device(self) -> bool:
        with QMutexLocker(self.mutex):
            self._connected = True
            self.device_connected.emit(True)
            return True

    def disconnect_device(self):
        with QMutexLocker(self.mutex):
            self._connected = False
            self.device_connected.emit(False)

    def is_connected(self) -> bool:
        return self._connected

    def set_mode(self, mode: str):
        with QMutexLocker(self.mutex):
            self._mode = mode

    def start_channel(self, channel_id: int):
        with QMutexLocker(self.mutex):
            if channel_id in self.channels:
                self.channels[channel_id].start()
                self.channel_state_changed.emit(channel_id, True)

    def stop_channel(self, channel_id: int):
        with QMutexLocker(self.mutex):
            if channel_id in self.channels:
                self.channels[channel_id].stop()
                self.channel_state_changed.emit(channel_id, False)

    def start_all(self):
        with QMutexLocker(self.mutex):
            for ch in self.channels.values():
                ch.start()

    def stop_all(self):
        with QMutexLocker(self.mutex):
            for ch in self.channels.values():
                ch.stop()

    def get_channel_data(self, channel_id: int) -> Optional[ChannelData]:
        with QMutexLocker(self.mutex):
            return self.channels.get(channel_id)

    def get_all_channels_status(self) -> Dict[int, dict]:
        with QMutexLocker(self.mutex):
            status = {}
            for ch_id, ch in self.channels.items():
                status[ch_id] = {
                    "running": ch.is_running,
                    "current": ch.current,
                    "voltage": ch.voltage,
                    "temperature": ch.temperature,
                    "capacity": ch.capacity,
                    "cycle_count": ch.cycle_count,
                    "time_elapsed": ch.time_elapsed,
                }
            return status

    def run(self):
        self._running = True
        while self._running:
            if self._connected:
                with QMutexLocker(self.mutex):
                    for ch_id, ch in self.channels.items():
                        ch.update(self._sample_interval, self._mode)
                        self.data_updated.emit(ch_id, {
                            "current": ch.current,
                            "voltage": ch.voltage,
                            "temperature": ch.temperature,
                            "capacity": ch.capacity,
                            "time": ch.time_elapsed,
                        })
            time.sleep(self._sample_interval)

    def stop_thread(self):
        self._running = False
        self.wait()
