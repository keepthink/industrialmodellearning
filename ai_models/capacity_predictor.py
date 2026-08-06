import numpy as np
from typing import Dict, Any, Optional
from .base_model import BaseAIModel


class CapacityDefectPredictor(BaseAIModel):
    def __init__(self, model_path: Optional[str] = None):
        super().__init__("看开头判全身 - 电芯分容容量缺陷预测模块", model_path)
        self.input_seq_len = 128
        self.n_features = 3
        self.n_classes = 3
        self.n_regressions = 3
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
        self._conv1_w = np.random.randn(8, 3, 5).astype(np.float32) * 0.1
        self._conv1_b = np.zeros(8, dtype=np.float32)
        self._conv2_w = np.random.randn(16, 8, 3).astype(np.float32) * 0.1
        self._conv2_b = np.zeros(16, dtype=np.float32)
        self._fc_reg_w = np.random.randn(3, 16 * 30).astype(np.float32) * 0.01
        self._fc_reg_b = np.array([2.5, 0.002, 0.95], dtype=np.float32)
        self._fc_cls_w = np.random.randn(3, 16 * 30).astype(np.float32) * 0.01
        self._fc_cls_b = np.array([2.0, -1.0, -1.0], dtype=np.float32)

    def predict(self, input_data: np.ndarray) -> Dict[str, Any]:
        self._simulate_inference_time(1.0, 3.0)
        self.inference_count += 1

        if input_data.ndim == 2:
            input_data = input_data[np.newaxis, ...]

        if self._use_onnx and self._onnx_session:
            return self._predict_onnx(input_data)
        else:
            return self._predict_dummy(input_data)

    def _predict_onnx(self, input_data: np.ndarray) -> Dict[str, Any]:
        input_name = self._onnx_session.get_inputs()[0].name
        outputs = self._onnx_session.run(None, {input_name: input_data.astype(np.float32)})

        reg_output = outputs[0]
        cls_logits = outputs[1]

        cls_probs = self._softmax(cls_logits)
        cls_pred = np.argmax(cls_probs, axis=1)

        nominal_capacity = 2.5
        capacity = np.clip(reg_output[:, 0], nominal_capacity * 0.8, nominal_capacity * 1.2)
        dcr = np.clip(np.abs(reg_output[:, 1]), 0.0001, 0.05)
        soh = np.clip(reg_output[:, 2], 0.5, 1.0)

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

    def _predict_dummy(self, input_data: np.ndarray) -> Dict[str, Any]:
        batch_size = input_data.shape[0]

        x = self._conv1d(input_data, self._conv1_w, self._conv1_b, stride=2)
        x = np.maximum(x, 0)
        x = self._conv1d(x, self._conv2_w, self._conv2_b, stride=2)
        x = np.maximum(x, 0)

        x_flat = x.reshape(batch_size, -1)

        reg_output = x_flat @ self._fc_reg_w.T + self._fc_reg_b
        cls_logits = x_flat @ self._fc_cls_w.T + self._fc_cls_b

        cls_probs = self._softmax(cls_logits)
        cls_pred = np.argmax(cls_probs, axis=1)

        nominal_capacity = 2.5
        capacity = np.clip(reg_output[:, 0], nominal_capacity * 0.9, nominal_capacity * 1.1)
        dcr = np.clip(np.abs(reg_output[:, 1]), 0.001, 0.01)
        soh = np.clip(reg_output[:, 2], 0.8, 1.0)

        defect_labels = {0: "A级良品", 1: "微短路次品", 2: "极耳虚焊次品"}
        defects = [defect_labels[int(c)] for c in cls_pred]

        return {
            "capacity": capacity.tolist(),
            "dcr": dcr.tolist(),
            "soh": soh.tolist(),
            "defect_class": cls_pred.tolist(),
            "defect_label": defects,
            "class_probabilities": cls_probs.tolist(),
            "inference_time_ms": np.random.uniform(2.0, 5.0),
            "model_source": "simulation"
        }

    def _conv1d(self, x, weight, bias, stride=1):
        batch, in_channels, length = x.shape
        out_channels, _, kernel_size = weight.shape
        out_length = (length - kernel_size) // stride + 1
        output = np.zeros((batch, out_channels, out_length), dtype=np.float32)
        for b in range(batch):
            for oc in range(out_channels):
                for ic in range(in_channels):
                    for i in range(out_length):
                        start = i * stride
                        output[b, oc, i] += np.sum(x[b, ic, start:start + kernel_size] * weight[oc, ic, :])
                output[b, oc, :] += bias[oc]
        return output

    def _softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "name": self.model_name,
            "architecture": "Tiny 1D-CNN 多输出头（回归 + 分类）",
            "params": "30K~80K",
            "model_size": "30~90KB",
            "input_shape": f"[batch, {self.n_features}, {self.input_seq_len}]",
            "outputs": ["容量Ah", "DCRΩ", "SOH", "缺陷分类"],
            "is_loaded": self.is_loaded,
            "inference_count": self.inference_count,
            "model_source": "ONNX" if self._use_onnx else "模拟",
            "model_path": self.model_path or "无"
        }
