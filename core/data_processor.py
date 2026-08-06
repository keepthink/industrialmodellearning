import numpy as np
from scipy import signal
from typing import Tuple, Optional


class TimeSeriesProcessor:
    def __init__(self):
        self.eps = 1e-8

    def remove_outliers(self, data: np.ndarray, threshold: float = 3.0) -> np.ndarray:
        median = np.median(data, axis=-1, keepdims=True)
        mad = np.median(np.abs(data - median), axis=-1, keepdims=True)
        mad_scaled = 1.4826 * mad + self.eps
        diff = np.abs(data - median)
        mask = diff < threshold * mad_scaled
        result = data.copy()
        result[~mask] = np.interp(
            np.arange(len(data.flatten()))[~mask.flatten()],
            np.arange(len(data.flatten()))[mask.flatten()],
            data.flatten()[mask.flatten()]
        ).reshape(data.shape)
        return result

    def smooth(self, data: np.ndarray, window_len: int = 5) -> np.ndarray:
        if data.ndim == 1:
            kernel = np.ones(window_len) / window_len
            return np.convolve(data, kernel, mode='same')
        else:
            result = np.zeros_like(data)
            for i in range(data.shape[0]):
                kernel = np.ones(window_len) / window_len
                result[i] = np.convolve(data[i], kernel, mode='same')
            return result

    def standardize(self, data: np.ndarray, mean: Optional[np.ndarray] = None,
                    std: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if mean is None:
            mean = np.mean(data, axis=-1, keepdims=True)
        if std is None:
            std = np.std(data, axis=-1, keepdims=True) + self.eps
        normalized = (data - mean) / std
        return normalized, mean, std

    def normalize_minmax(self, data: np.ndarray, min_val: Optional[np.ndarray] = None,
                         max_val: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if min_val is None:
            min_val = np.min(data, axis=-1, keepdims=True)
        if max_val is None:
            max_val = np.max(data, axis=-1, keepdims=True) + self.eps
        normalized = 2 * (data - min_val) / (max_val - min_val) - 1
        return normalized, min_val, max_val

    def sliding_window(self, data: np.ndarray, window_size: int,
                       step: int = 1) -> np.ndarray:
        if data.ndim == 1:
            n_samples = (len(data) - window_size) // step + 1
            result = np.zeros((n_samples, window_size))
            for i in range(n_samples):
                result[i] = data[i * step:i * step + window_size]
            return result
        else:
            n_features = data.shape[0]
            n_samples = (data.shape[1] - window_size) // step + 1
            result = np.zeros((n_samples, n_features, window_size))
            for i in range(n_samples):
                result[i] = data[:, i * step:i * step + window_size]
            return result

    def resample(self, data: np.ndarray, target_len: int) -> np.ndarray:
        if data.ndim == 1:
            return signal.resample(data, target_len)
        else:
            result = np.zeros((data.shape[0], target_len))
            for i in range(data.shape[0]):
                result[i] = signal.resample(data[i], target_len)
            return result

    def clean_pipeline(self, current: np.ndarray, voltage: np.ndarray,
                       temperature: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        current_clean = self.remove_outliers(current)
        voltage_clean = self.remove_outliers(voltage)
        temperature_clean = self.remove_outliers(temperature)

        current_clean = self.smooth(current_clean, window_len=3)
        voltage_clean = self.smooth(voltage_clean, window_len=3)
        temperature_clean = self.smooth(temperature_clean, window_len=3)

        return current_clean, voltage_clean, temperature_clean

    def prepare_input_tensor(self, current: np.ndarray, voltage: np.ndarray,
                             temperature: np.ndarray, target_len: int = 128) -> np.ndarray:
        current_c, voltage_c, temperature_c = self.clean_pipeline(current, voltage, temperature)

        if len(current_c) != target_len:
            current_c = self.resample(current_c, target_len)
            voltage_c = self.resample(voltage_c, target_len)
            temperature_c = self.resample(temperature_c, target_len)

        current_n, _, _ = self.normalize_minmax(current_c)
        voltage_n, _, _ = self.normalize_minmax(voltage_c)
        temperature_n, _, _ = self.normalize_minmax(temperature_c)

        tensor = np.stack([current_n, voltage_n, temperature_n], axis=0)
        tensor = tensor.astype(np.float32)
        return tensor
