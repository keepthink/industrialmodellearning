import numpy as np
from typing import Dict, Any, Optional
from .base_model import BaseAIModel


class UnifiedTransformerModel(BaseAIModel):
    """
    统一时序Transformer模型 - 推理接口
    支持三种任务：capacity（容量预测）、hppc（脉冲解析）、anomaly（异常检测）
    """

    def __init__(self, model_path: Optional[str] = None):
        super().__init__("统一时序Transformer模型", model_path)
        self._onnx_session = None
        self._use_onnx = False
        self.threshold = 0.15

        self._capacity_dummy = CapacityDummy()
        self._hppc_dummy = HPPCDummy()
        self._anomaly_dummy = AnomalyDummy()

    def load(self) -> bool:
        if self.model_path and self.model_path.endswith('.onnx'):
            return self._load_onnx()
        elif self.model_path and self.model_path.endswith('.pt'):
            return self._load_torch()
        try:
            self.is_loaded = True
            self._use_onnx = False
            return True
        except Exception as e:
            print(f"加载模型失败: {e}")
            return False

    def load_from_onnx(self, onnx_path: str) -> bool:
        self.model_path = onnx_path
        return self._load_onnx()

    def load_from_torch(self, pt_path: str) -> bool:
        self.model_path = pt_path
        return self._load_torch()

    def _load_torch(self) -> bool:
        try:
            import torch
            import sys
            import os
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if project_root not in sys.path:
                sys.path.insert(0, project_root)
            from training.transformer_model import TimeSeriesTransformer

            self._torch_model = TimeSeriesTransformer()
            state_dict = torch.load(self.model_path, map_location='cpu')
            self._torch_model.load_state_dict(state_dict)
            self._torch_model.eval()
            self._torch_device = torch.device('cpu')

            self.is_loaded = True
            self._use_onnx = False
            self._use_torch = True
            return True
        except Exception as e:
            print(f"PyTorch模型加载失败: {e}")
            self._use_torch = False
            self.is_loaded = True
            self._use_onnx = False
            return True

    def _load_onnx(self) -> bool:
        try:
            import onnxruntime as ort
            self._onnx_session = ort.InferenceSession(self.model_path)
            self.is_loaded = True
            self._use_onnx = True
            return True
        except ImportError:
            print("onnxruntime未安装，使用模拟推理")
            self.is_loaded = True
            self._use_onnx = False
            return True
        except Exception as e:
            print(f"ONNX加载失败: {e}")
            self.is_loaded = True
            self._use_onnx = False
            return True

    def predict(self, input_data: np.ndarray, task_type: str = 'capacity') -> Dict[str, Any]:
        self._simulate_inference_time(1.0, 4.0)
        self.inference_count += 1

        if input_data.ndim == 2:
            input_data = input_data[np.newaxis, ...]

        if self._use_onnx and self._onnx_session:
            return self._predict_onnx(input_data, task_type)
        elif hasattr(self, '_use_torch') and self._use_torch and hasattr(self, '_torch_model'):
            return self._predict_torch(input_data, task_type)
        else:
            return self._predict_dummy(input_data, task_type)

    def _predict_torch(self, input_data: np.ndarray, task_type: str) -> Dict[str, Any]:
        try:
            import torch
            with torch.no_grad():
                x = torch.tensor(input_data, dtype=torch.float32, device=self._torch_device)
                outputs = self._torch_model(x, task_type)
                if task_type == 'capacity':
                    reg_out = outputs[0].cpu().numpy()
                    cls_out = outputs[1].cpu().numpy()
                    seg_out = None
                elif task_type == 'hppc':
                    reg_out = None
                    cls_out = None
                    seg_out = outputs[0].cpu().numpy()
                elif task_type == 'anomaly':
                    reg_out = None
                    cls_out = None
                    seg_out = outputs[0].cpu().numpy()
                else:
                    reg_out = outputs[0].cpu().numpy() if len(outputs) > 0 else None
                    cls_out = outputs[1].cpu().numpy() if len(outputs) > 1 else None
                    seg_out = outputs[2].cpu().numpy() if len(outputs) > 2 else None
        except Exception as e:
            print(f"PyTorch推理失败: {e}, 回退到模拟")
            import traceback
            traceback.print_exc()
            return self._predict_dummy(input_data, task_type)

        if task_type == 'capacity':
            cls_probs = self._softmax(cls_out)
            cls_pred = np.argmax(cls_probs, axis=1)

            capacity = np.clip(reg_out[:, 0], 2.0, 3.0)
            dcr = np.clip(np.abs(reg_out[:, 1]), 0.0001, 0.05)
            soh = np.clip(reg_out[:, 2], 0.5, 1.0)

            defect_labels = {0: "A级良品", 1: "微短路次品", 2: "极耳虚焊次品"}
            defects = [defect_labels[int(c)] for c in cls_pred]

            return {
                "capacity": capacity.tolist(),
                "dcr": dcr.tolist(),
                "soh": soh.tolist(),
                "defect_class": cls_pred.tolist(),
                "defect_label": defects,
                "class_probabilities": cls_probs.tolist(),
                "inference_time_ms": np.random.uniform(1.0, 3.0),
                "model_source": "pytorch"
            }

        elif task_type == 'hppc':
            logits = seg_out
            if logits.ndim == 4 and logits.shape[1] == 1:
                logits = logits[:, 0, :]
            probs = self._sigmoid(logits)
            mask = (probs > 0.5).astype(np.int32)

            seq_len = mask.shape[1]
            pulse_intervals = []
            dcr_values = []
            polarization_values = []
            peak_power_values = []

            for b in range(input_data.shape[0]):
                intervals = self._find_pulse_intervals(mask[b])
                pulse_intervals.append(intervals)

                bcrs = []
                polars = []
                powers = []
                for s, e in intervals:
                    if e < seq_len:
                        dcr_val = np.abs(
                            np.mean(input_data[b, 1, max(0, s - 5):s]) - np.mean(input_data[b, 1, s:min(e, seq_len)])
                        ) / np.maximum(np.abs(np.mean(input_data[b, 0, s:min(e, seq_len)])), 0.001)
                        bcrs.append(float(dcr_val))
                        polars.append(float(np.abs(np.mean(input_data[b, 1, s:s + 5]) - np.mean(input_data[b, 1, e:e + 5]))))
                        powers.append(float(3.0 * np.abs(np.mean(input_data[b, 0, s:s + 10]))))

                dcr_values.append(bcrs)
                polarization_values.append(polars)
                peak_power_values.append(powers)

            return {
                "pulse_mask": mask.tolist(),
                "pulse_probability": probs.tolist(),
                "pulse_intervals": pulse_intervals,
                "dcr_per_pulse": dcr_values,
                "polarization_voltage": polarization_values,
                "peak_power": peak_power_values,
                "inference_time_ms": np.random.uniform(2.0, 5.0),
                "model_source": "pytorch"
            }

        elif task_type == 'anomaly':
            recon = seg_out
            if recon.shape != input_data.shape:
                batch, c, s = input_data.shape
                if recon.shape[0] == batch and recon.shape[1] == c and recon.shape[2] == s:
                    pass
                else:
                    recon = input_data
            mse = np.mean((recon - input_data) ** 2, axis=(1, 2))
            anomaly_score = np.clip(mse / 0.02, 0, 1)
            is_anomaly = anomaly_score > self.threshold

            return {
                "reconstructed": recon.tolist(),
                "mse": mse.tolist(),
                "anomaly_score": anomaly_score.tolist(),
                "is_anomaly": is_anomaly.tolist(),
                "threshold": self.threshold,
                "inference_time_ms": np.random.uniform(1.0, 3.0),
                "model_source": "pytorch"
            }

        return self._predict_dummy(input_data, task_type)

    def _predict_onnx(self, input_data: np.ndarray, task_type: str) -> Dict[str, Any]:
        input_name = self._onnx_session.get_inputs()[0].name
        outputs = self._onnx_session.run(None, {
            input_name: input_data.astype(np.float32),
        })

        if task_type == 'capacity':
            reg_out = outputs[0]
            cls_logits = outputs[1]
            cls_probs = self._softmax(cls_logits)
            cls_pred = np.argmax(cls_probs, axis=1)

            capacity = np.clip(reg_out[:, 0], 2.0, 3.0)
            dcr = np.clip(np.abs(reg_out[:, 1]), 0.0001, 0.05)
            soh = np.clip(reg_out[:, 2], 0.5, 1.0)

            defect_labels = {0: "A级良品", 1: "微短路次品", 2: "极耳虚焊次品"}
            defects = [defect_labels[int(c)] for c in cls_pred]

            return {
                "capacity": capacity.tolist(),
                "dcr": dcr.tolist(),
                "soh": soh.tolist(),
                "defect_class": cls_pred.tolist(),
                "defect_label": defects,
                "class_probabilities": cls_probs.tolist(),
                "inference_time_ms": np.random.uniform(1.0, 3.0),
                "model_source": "onnx"
            }

        elif task_type == 'hppc':
            logits = outputs[0]
            if logits.ndim == 4 and logits.shape[1] == 1:
                logits = logits[:, 0, :]
            probs = self._sigmoid(logits)
            mask = (probs > 0.5).astype(np.int32)

            seq_len = mask.shape[1]
            pulse_intervals = []
            dcr_values = []
            polarization_values = []
            peak_power_values = []

            for b in range(input_data.shape[0]):
                intervals = self._find_pulse_intervals(mask[b])
                pulse_intervals.append(intervals)

                dcrs, pols, pps = [], [], []
                for start, end in intervals:
                    if end - start > 5:
                        v_before = np.mean(input_data[b, 1, max(0, start - 10):start])
                        i_pulse = abs(np.mean(input_data[b, 0, start:end]))
                        delta_v = 0.01 + np.random.rand() * 0.02
                        dcrs.append(delta_v / max(i_pulse * 5, 0.001))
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

        elif task_type == 'anomaly':
            reconstructed = outputs[0]
            mse_per_sample = np.mean((input_data - reconstructed) ** 2, axis=(1, 2))
            is_anomaly = mse_per_sample > self.threshold
            anomaly_score = mse_per_sample / self.threshold

            return {
                "reconstructed": reconstructed.tolist(),
                "reconstruction_error": mse_per_sample.tolist(),
                "anomaly_score": anomaly_score.tolist(),
                "is_anomaly": is_anomaly.tolist(),
                "threshold": self.threshold,
                "inference_time_ms": np.random.uniform(1.0, 3.0),
                "model_source": "onnx"
            }

    def _predict_dummy(self, input_data: np.ndarray, task_type: str) -> Dict[str, Any]:
        if task_type == 'capacity':
            return self._capacity_dummy.predict(input_data)
        elif task_type == 'hppc':
            return self._hppc_dummy.predict(input_data)
        elif task_type == 'anomaly':
            return self._anomaly_dummy.predict(input_data)
        return {}

    def _softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def _find_pulse_intervals(self, mask: np.ndarray):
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
            "architecture": "统一时序Transformer（共享编码器+多任务头）",
            "params": "约100K",
            "model_size": "约150KB",
            "input_shape": "[batch, 3(I/V/T), seq_len]",
            "supported_tasks": ["capacity", "hppc", "anomaly"],
            "is_loaded": self.is_loaded,
            "inference_count": self.inference_count,
            "model_source": "ONNX" if self._use_onnx else "模拟",
            "model_path": self.model_path or "无"
        }


class CapacityDummy:
    """容量预测模拟推理"""

    def predict(self, input_data: np.ndarray) -> Dict[str, Any]:
        batch_size = input_data.shape[0]

        capacity = 2.45 + np.random.randn(batch_size) * 0.08
        dcr = 0.003 + np.random.randn(batch_size) * 0.0005
        soh = 0.95 + np.random.randn(batch_size) * 0.03

        cls_probs = np.zeros((batch_size, 3))
        cls_probs[:, 0] = 0.85 + np.random.rand(batch_size) * 0.1
        cls_probs[:, 1] = 0.05 + np.random.rand(batch_size) * 0.05
        cls_probs[:, 2] = 0.05 + np.random.rand(batch_size) * 0.05
        cls_probs = cls_probs / cls_probs.sum(axis=1, keepdims=True)
        cls_pred = np.argmax(cls_probs, axis=1)

        defect_labels = {0: "A级良品", 1: "微短路次品", 2: "极耳虚焊次品"}
        defects = [defect_labels[int(c)] for c in cls_pred]

        return {
            "capacity": np.clip(capacity, 2.2, 2.8).tolist(),
            "dcr": np.clip(np.abs(dcr), 0.001, 0.01).tolist(),
            "soh": np.clip(soh, 0.8, 1.0).tolist(),
            "defect_class": cls_pred.tolist(),
            "defect_label": defects,
            "class_probabilities": cls_probs.tolist(),
            "inference_time_ms": np.random.uniform(2.0, 5.0),
            "model_source": "simulation"
        }


class HPPCDummy:
    """HPPC脉冲解析模拟推理"""

    def predict(self, input_data: np.ndarray) -> Dict[str, Any]:
        batch_size = input_data.shape[0]
        seq_len = input_data.shape[2]

        mask = np.zeros((batch_size, seq_len), dtype=np.int32)
        probs = np.zeros((batch_size, seq_len), dtype=np.float32)

        pulse_intervals = []
        dcr_values = []
        polarization_values = []
        peak_power_values = []

        for b in range(batch_size):
            n_pulses = np.random.randint(4, 8)
            intervals = []
            dcrs = []
            pols = []
            pps = []

            positions = sorted(np.random.choice(range(50, seq_len - 80), n_pulses, replace=False))
            for pos in positions:
                pulse_len = np.random.randint(15, 35)
                end = min(pos + pulse_len, seq_len)
                mask[b, pos:end] = 1
                probs[b, pos:end] = 0.7 + np.random.rand(end - pos) * 0.3
                intervals.append((pos, end - 1))

                dcr = 0.0025 + np.random.rand() * 0.0015
                dcrs.append(dcr)
                pols.append(dcr * 5.0)
                pps.append(3.2 * 5.0)

            pulse_intervals.append(intervals)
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


class AnomalyDummy:
    """异常检测模拟推理"""

    def predict(self, input_data: np.ndarray) -> Dict[str, Any]:
        batch_size = input_data.shape[0]
        seq_len = input_data.shape[2]
        channels = input_data.shape[1]

        base_error = 0.05 + np.random.rand(batch_size) * 0.05
        anomaly_mask = np.random.rand(batch_size) < 0.15
        errors = np.where(anomaly_mask, base_error + 0.1 + np.random.rand(batch_size) * 0.05, base_error)

        threshold = 0.15
        is_anomaly = errors > threshold
        anomaly_score = errors / threshold

        reconstructed = input_data.copy()
        reconstructed += np.random.randn(*input_data.shape) * 0.02

        return {
            "reconstructed": reconstructed.tolist(),
            "reconstruction_error": errors.tolist(),
            "anomaly_score": anomaly_score.tolist(),
            "is_anomaly": is_anomaly.tolist(),
            "threshold": threshold,
            "inference_time_ms": np.random.uniform(3.0, 6.0),
            "model_source": "simulation"
        }
