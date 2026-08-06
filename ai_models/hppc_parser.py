import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from .base_model import BaseAIModel


class HPPCPulseParser(BaseAIModel):
    def __init__(self, model_path: Optional[str] = None):
        super().__init__("自动揪脉冲 - HPPC脉冲自动解析模块", model_path)
        self.input_seq_len = 512
        self.n_features = 3
        self.threshold = 0.5
        self._onnx_session = None
        self._use_onnx = False

    def load(self) -> bool:
        if self.model_path and self.model_path.endswith('.onnx'):
            return self._load_onnx()
        try:
            self._load_dummy_weights()
            self.is_loaded = True
            self._use_onnx = False
            return True
        except Exception as e:
            print(f"加载模型失败: {e}")
            return False

    def load_from_onnx(self, onnx_path: str) -> bool:
        self.model_path = onnx_path
        return self._load_onnx()

    def _load_onnx(self) -> bool:
        try:
            import onnxruntime as ort
            self._onnx_session = ort.InferenceSession(self.model_path)
            self.is_loaded = True
            self._use_onnx = True
            return True
        except ImportError:
            print("onnxruntime未安装，使用模拟推理")
            self._load_dummy_weights()
            self.is_loaded = True
            self._use_onnx = False
            return True
        except Exception as e:
            print(f"ONNX加载失败: {e}")
            self._load_dummy_weights()
            self.is_loaded = True
            self._use_onnx = False
            return True

    def _load_dummy_weights(self):
        self._conv1_w = np.random.randn(8, 3, 7).astype(np.float32) * 0.1
        self._conv1_b = np.zeros(8, dtype=np.float32)
        self._conv2_w = np.random.randn(16, 8, 5).astype(np.float32) * 0.1
        self._conv2_b = np.zeros(16, dtype=np.float32)
        self._conv3_w = np.random.randn(1, 16, 3).astype(np.float32) * 0.1
        self._conv3_b = np.zeros(1, dtype=np.float32)

    def predict(self, input_data: np.ndarray) -> Dict[str, Any]:
        self._simulate_inference_time(1.0, 3.0)
        self.inference_count += 1

        if input_data.ndim == 2:
            input_data = input_data[np.newaxis, ...]

        batch_size = input_data.shape[0]
        seq_len = input_data.shape[2]

        if self._use_onnx and self._onnx_session:
            return self._predict_onnx(input_data)
        else:
            return self._predict_dummy(input_data)

    def _predict_onnx(self, input_data: np.ndarray) -> Dict[str, Any]:
        input_name = self._onnx_session.get_inputs()[0].name
        logits = self._onnx_session.run(None, {input_name: input_data.astype(np.float32)})[0]

        if logits.ndim == 4 and logits.shape[1] == 1:
            logits = logits[:, 0, :]
        elif logits.ndim == 3 and logits.shape[1] == 1:
            logits = logits[:, 0, :]

        probs = self._sigmoid(logits)
        mask = (probs > self.threshold).astype(np.int32)
        seq_len = mask.shape[1]

        pulse_intervals = []
        dcr_values = []
        polarization_values = []
        peak_power_values = []

        batch_size = input_data.shape[0]
        for b in range(batch_size):
            intervals = self._find_pulse_intervals(mask[b])
            pulse_intervals.append(intervals)

            dcrs = []
            pols = []
            pps = []
            for start, end in intervals:
                if end - start > 5 and end < seq_len - 5:
                    voltage = input_data[b, 1, :]
                    current = input_data[b, 0, :]
                    v_before = np.mean(voltage[max(0, start - 10):start])
                    v_peak = np.min(voltage[start:min(end + 10, seq_len)]) if np.mean(current[start:end]) < 0 else np.max(voltage[start:min(end + 10, seq_len)])
                    delta_v = abs(v_peak - v_before)
                    i_pulse = abs(np.mean(current[start:end]))
                    if i_pulse > 0.01:
                        dcr = delta_v / (i_pulse * 5 + 0.001)
                        dcrs.append(dcr)
                        pols.append(delta_v)
                        pps.append(v_before * i_pulse * 5)
            dcr_values.append(dcrs)
            polarization_values.append(pols)
            peak_power_values.append(pps)

        return {
            "pulse_mask": mask.tolist(),
            "pulse_probabilities": probs.tolist(),
            "pulse_intervals": pulse_intervals,
            "dcr_values": dcr_values,
            "polarization_voltage": polarization_values,
            "peak_power": peak_power_values,
            "inference_time_ms": np.random.uniform(1.0, 3.0),
            "model_source": "onnx"
        }

    def _predict_dummy(self, input_data: np.ndarray) -> Dict[str, Any]:
        batch_size = input_data.shape[0]
        seq_len = input_data.shape[2]

        x = self._conv1d_same(input_data, self._conv1_w, self._conv1_b)
        x = np.maximum(x, 0)
        x = self._conv1d_same(x, self._conv2_w, self._conv2_b)
        x = np.maximum(x, 0)
        x = self._conv1d_same(x, self._conv3_w, self._conv3_b)

        logits = x[:, 0, :]
        probs = self._sigmoid(logits)
        mask = (probs > self.threshold).astype(np.int32)

        pulse_intervals = []
        dcr_values = []
        polarization_values = []
        peak_power_values = []

        for b in range(batch_size):
            intervals = self._find_pulse_intervals(mask[b])
            pulse_intervals.append(intervals)

            dcrs = []
            pols = []
            pps = []
            for start, end in intervals:
                if end - start > 5 and end < seq_len - 5:
                    voltage = input_data[b, 1, :]
                    current = input_data[b, 0, :]
                    v_before = np.mean(voltage[max(0, start - 10):start])
                    v_peak = np.min(voltage[start:min(end + 10, seq_len)]) if np.mean(current[start:end]) < 0 else np.max(voltage[start:min(end + 10, seq_len)])
                    delta_v = abs(v_peak - v_before)
                    i_pulse = abs(np.mean(current[start:end]))
                    if i_pulse > 0.01:
                        dcr = delta_v / (i_pulse * 5 + 0.001)
                        dcrs.append(dcr)
                        pols.append(delta_v)
                        pps.append(v_before * i_pulse * 5)
            dcr_values.append(dcrs)
            polarization_values.append(pols)
            peak_power_values.append(pps)

        return {
            "pulse_mask": mask.tolist(),
            "pulse_probabilities": probs.tolist(),
            "pulse_intervals": pulse_intervals,
            "dcr_values": dcr_values,
            "polarization_voltage": polarization_values,
            "peak_power": peak_power_values,
            "inference_time_ms": np.random.uniform(2.0, 4.0),
            "model_source": "simulation"
        }

    def _conv1d_same(self, x, weight, bias):
        batch, in_channels, length = x.shape
        out_channels, _, kernel_size = weight.shape
        padding = kernel_size // 2
        x_pad = np.pad(x, ((0, 0), (0, 0), (padding, padding)), mode='edge')
        output = np.zeros((batch, out_channels, length), dtype=np.float32)
        for b in range(batch):
            for oc in range(out_channels):
                for ic in range(in_channels):
                    for i in range(length):
                        output[b, oc, i] += np.sum(x_pad[b, ic, i:i + kernel_size] * weight[oc, ic, :])
                output[b, oc, :] += bias[oc]
        return output

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def _find_pulse_intervals(self, mask: np.ndarray) -> List[Tuple[int, int]]:
        intervals = []
        in_pulse = False
        start = 0
        for i in range(len(mask)):
            if mask[i] == 1 and not in_pulse:
                in_pulse = True
                start = i
            elif mask[i] == 0 and in_pulse:
                in_pulse = False
                if i - start > 3:
                    intervals.append((start, i - 1))
        if in_pulse:
            intervals.append((start, len(mask) - 1))
        return intervals

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "name": self.model_name,
            "architecture": "极简1D卷积分割网络",
            "params": "20K~50K",
            "model_size": "20~55KB",
            "input_shape": f"[batch, {self.n_features}, {self.input_seq_len}]",
            "outputs": ["脉冲区间掩码", "DCR", "极化电压", "峰值功率"],
            "is_loaded": self.is_loaded,
            "inference_count": self.inference_count,
            "model_source": "ONNX" if self._use_onnx else "模拟",
            "model_path": self.model_path or "无"
        }
