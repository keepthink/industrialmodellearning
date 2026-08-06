import numpy as np
import pandas as pd
import os
from typing import Tuple, List, Dict
from scipy import signal


class BatteryDataGenerator:
    """电池充放电模拟数据生成器"""

    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        self.nominal_voltage = 3.2
        self.nominal_capacity = 2.5
        self.nominal_dcr = 0.003

    def generate_capacity_dataset(self, n_samples: int = 500, seq_len: int = 128,
                                   defect_ratio: float = 0.2) -> Dict:
        """
        生成分容容量预测数据集

        参数说明:
            n_samples: 样本数量
            seq_len: 输入时序长度（充电前10%区间）
            defect_ratio: 次品比例

        返回:
            dict: 包含以下键
                - X: 输入特征 [n_samples, 3(I/V/T), seq_len]
                - y_reg: 回归标签 [n_samples, 3] (容量Ah, DCRΩ, SOH)
                - y_cls: 分类标签 [n_samples] (0=良品, 1=微短路, 2=极耳虚焊)
                - meta: 元数据信息
        """
        X = np.zeros((n_samples, 3, seq_len), dtype=np.float32)
        y_reg = np.zeros((n_samples, 3), dtype=np.float32)
        y_cls = np.zeros(n_samples, dtype=np.int64)

        t = np.linspace(0, 1, seq_len)

        for i in range(n_samples):
            rand = np.random.rand()

            if rand < 1 - defect_ratio:
                cls = 0
                capacity = self.nominal_capacity * (0.95 + np.random.rand() * 0.08)
                dcr = self.nominal_dcr * (0.8 + np.random.rand() * 0.4)
                soh = 0.92 + np.random.rand() * 0.08

                current = np.ones(seq_len) * (0.8 + np.random.rand() * 0.4)
                voltage = 3.2 + 0.3 * np.log1p(t * 5) + np.random.randn(seq_len) * 0.005
                voltage = np.clip(voltage, 3.0, 3.6)
                temperature = 25 + 2 * t + np.random.randn(seq_len) * 0.1

            elif rand < 1 - defect_ratio / 2:
                cls = 1
                capacity = self.nominal_capacity * (0.7 + np.random.rand() * 0.15)
                dcr = self.nominal_dcr * (1.5 + np.random.rand() * 1.0)
                soh = 0.75 + np.random.rand() * 0.1

                current = np.ones(seq_len) * (0.8 + np.random.rand() * 0.4)
                voltage = 3.15 + 0.25 * np.log1p(t * 5) + np.random.randn(seq_len) * 0.01
                voltage += np.sin(t * 20) * 0.01
                voltage = np.clip(voltage, 3.0, 3.5)
                temperature = 27 + 4 * t + np.random.randn(seq_len) * 0.15

            else:
                cls = 2
                capacity = self.nominal_capacity * (0.6 + np.random.rand() * 0.2)
                dcr = self.nominal_dcr * (2.0 + np.random.rand() * 1.5)
                soh = 0.7 + np.random.rand() * 0.1

                current = np.ones(seq_len) * (0.8 + np.random.rand() * 0.4)
                current += np.sin(t * 30) * 0.1
                voltage = 3.1 + 0.2 * np.log1p(t * 5) + np.random.randn(seq_len) * 0.02
                voltage = np.clip(voltage, 2.9, 3.4)
                temperature = 28 + 5 * t + np.random.randn(seq_len) * 0.2

            X[i, 0] = current.astype(np.float32)
            X[i, 1] = voltage.astype(np.float32)
            X[i, 2] = temperature.astype(np.float32)

            y_reg[i, 0] = capacity
            y_reg[i, 1] = dcr
            y_reg[i, 2] = soh
            y_cls[i] = cls

        perm = np.random.permutation(n_samples)
        X = X[perm]
        y_reg = y_reg[perm]
        y_cls = y_cls[perm]

        return {
            "X": X,
            "y_reg": y_reg,
            "y_cls": y_cls,
            "meta": {
                "n_samples": n_samples,
                "seq_len": seq_len,
                "class_distribution": {
                    "良品(A级)": int(np.sum(y_cls == 0)),
                    "微短路次品": int(np.sum(y_cls == 1)),
                    "极耳虚焊次品": int(np.sum(y_cls == 2)),
                },
                "feature_names": ["电流I(A)", "电压V(V)", "温度T(°C)"],
                "regression_labels": ["容量(Ah)", "DCR(Ω)", "SOH"],
                "classification_labels": ["A级良品", "微短路次品", "极耳虚焊次品"],
            }
        }

    def generate_hppc_dataset(self, n_samples: int = 200, seq_len: int = 512) -> Dict:
        """
        生成HPPC脉冲解析数据集

        参数说明:
            n_samples: 样本数量
            seq_len: 时序长度

        返回:
            dict: 包含以下键
                - X: 输入特征 [n_samples, 3, seq_len]
                - y: 脉冲掩码 [n_samples, seq_len] (0=非脉冲, 1=脉冲)
                - meta: 元数据信息
        """
        X = np.zeros((n_samples, 3, seq_len), dtype=np.float32)
        y = np.zeros((n_samples, seq_len), dtype=np.float32)

        for i in range(n_samples):
            t = np.arange(seq_len)
            current = np.zeros(seq_len)
            voltage = np.ones(seq_len) * (3.3 + np.random.randn() * 0.05)
            temperature = 25 + np.random.randn(seq_len) * 0.2 + np.linspace(0, 2, seq_len)

            n_pulses = np.random.randint(4, 10)
            pulse_positions = sorted(np.random.choice(range(50, seq_len - 80), n_pulses, replace=False))

            for pos in pulse_positions:
                pulse_len = np.random.randint(20, 50)
                end = min(pos + pulse_len, seq_len)
                is_charge = np.random.rand() > 0.5
                pulse_current = (1 if is_charge else -1) * (3 + np.random.rand() * 4)

                current[pos:end] = pulse_current
                voltage_change = pulse_current * 0.003 * np.linspace(0, 1, end - pos)
                voltage[pos:end] += voltage_change
                y[i, pos:end] = 1.0

            voltage += np.random.randn(seq_len) * 0.003

            X[i, 0] = current.astype(np.float32)
            X[i, 1] = voltage.astype(np.float32)
            X[i, 2] = temperature.astype(np.float32)

        return {
            "X": X,
            "y": y,
            "meta": {
                "n_samples": n_samples,
                "seq_len": seq_len,
                "feature_names": ["电流I(A)", "电压V(V)", "温度T(°C)"],
                "task": "HPPC脉冲区间分割",
            }
        }

    def generate_anomaly_dataset(self, n_normal: int = 300, n_anomaly: int = 30,
                                  seq_len: int = 256) -> Dict:
        """
        生成老化异常检测数据集

        参数说明:
            n_normal: 正常样本数量
            n_anomaly: 异常样本数量
            seq_len: 时序长度

        返回:
            dict: 包含以下键
                - X_train: 训练集（仅正常） [n_normal, 3, seq_len]
                - X_test: 测试集 [n_normal//2 + n_anomaly, 3, seq_len]
                - y_test: 测试标签 [n_normal//2 + n_anomaly] (0=正常, 1=异常)
                - meta: 元数据信息
        """
        def generate_normal_curve(n):
            X = np.zeros((n, 3, seq_len), dtype=np.float32)
            t = np.linspace(0, 1, seq_len)

            for i in range(n):
                current = np.sin(t * np.pi) * 1.5 + np.random.randn(seq_len) * 0.02
                voltage = 3.2 + 0.35 * np.sin(t * np.pi + np.pi) + np.random.randn(seq_len) * 0.003
                temperature = 25 + 3 * t + np.random.randn(seq_len) * 0.1

                X[i, 0] = current.astype(np.float32)
                X[i, 1] = voltage.astype(np.float32)
                X[i, 2] = temperature.astype(np.float32)
            return X

        def generate_anomaly_curve(n):
            X = np.zeros((n, 3, seq_len), dtype=np.float32)
            t = np.linspace(0, 1, seq_len)

            for i in range(n):
                anom_type = np.random.randint(0, 3)

                if anom_type == 0:
                    current = np.sin(t * np.pi) * 1.5 + np.random.randn(seq_len) * 0.05
                    pos = np.random.randint(seq_len // 4, 3 * seq_len // 4)
                    width = np.random.randint(20, 60)
                    current[max(0, pos - width):min(seq_len, pos + width)] *= 0.6
                    voltage = 3.2 + 0.35 * np.sin(t * np.pi + np.pi) + np.random.randn(seq_len) * 0.008
                    voltage[max(0, pos - width):min(seq_len, pos + width)] += 0.05
                    temperature = 25 + 5 * t + np.random.randn(seq_len) * 0.15

                elif anom_type == 1:
                    current = np.sin(t * np.pi) * 1.5 + np.random.randn(seq_len) * 0.03
                    voltage = 3.2 + 0.3 * np.sin(t * np.pi + np.pi) + np.random.randn(seq_len) * 0.005
                    voltage += np.sin(t * 50) * 0.01
                    temperature = 25 + 4 * t + np.random.randn(seq_len) * 0.2

                else:
                    current = np.sin(t * np.pi) * 1.4 + np.random.randn(seq_len) * 0.04
                    voltage = 3.15 + 0.3 * np.sin(t * np.pi + np.pi) + np.random.randn(seq_len) * 0.006
                    temperature = 28 + 6 * t + np.sin(t * 10) * 0.5 + np.random.randn(seq_len) * 0.15

                X[i, 0] = current.astype(np.float32)
                X[i, 1] = voltage.astype(np.float32)
                X[i, 2] = temperature.astype(np.float32)
            return X

        X_normal = generate_normal_curve(n_normal)
        X_anomaly = generate_anomaly_curve(n_anomaly)

        n_train = int(n_normal * 0.7)
        X_train = X_normal[:n_train]

        X_test = np.concatenate([X_normal[n_train:], X_anomaly], axis=0)
        y_test = np.concatenate([
            np.zeros(n_normal - n_train, dtype=np.int64),
            np.ones(n_anomaly, dtype=np.int64)
        ])

        perm = np.random.permutation(len(X_test))
        X_test = X_test[perm]
        y_test = y_test[perm]

        return {
            "X_train": X_train,
            "X_test": X_test,
            "y_test": y_test,
            "meta": {
                "n_train_normal": n_train,
                "n_test_normal": n_normal - n_train,
                "n_test_anomaly": n_anomaly,
                "seq_len": seq_len,
                "feature_names": ["电流I(A)", "电压V(V)", "温度T(°C)"],
                "task": "无监督异常检测（仅正常样本训练）",
            }
        }

    def save_dataset_csv(self, dataset: Dict, output_dir: str, prefix: str = "dataset"):
        """保存数据集为CSV文件"""
        os.makedirs(output_dir, exist_ok=True)

        if "X" in dataset and "y_reg" in dataset:
            X = dataset["X"]
            y_reg = dataset["y_reg"]
            y_cls = dataset["y_cls"]

            data_list = []
            for i in range(len(X)):
                row = {
                    "sample_id": i,
                    "capacity_Ah": y_reg[i, 0],
                    "dcr_Ohm": y_reg[i, 1],
                    "soh": y_reg[i, 2],
                    "defect_class": y_cls[i],
                }
                for t in range(X.shape[2]):
                    row[f"I_{t}"] = X[i, 0, t]
                    row[f"V_{t}"] = X[i, 1, t]
                    row[f"T_{t}"] = X[i, 2, t]
                data_list.append(row)

            df = pd.DataFrame(data_list)
            df.to_csv(os.path.join(output_dir, f"{prefix}_capacity.csv"), index=False, encoding='utf-8-sig')

        if "X" in dataset and "y" in dataset and dataset["meta"].get("task", "").startswith("HPPC"):
            X = dataset["X"]
            y = dataset["y"]
            data_list = []
            for i in range(len(X)):
                row = {"sample_id": i}
                for t in range(X.shape[2]):
                    row[f"I_{t}"] = X[i, 0, t]
                    row[f"V_{t}"] = X[i, 1, t]
                    row[f"T_{t}"] = X[i, 2, t]
                    row[f"pulse_{t}"] = y[i, t]
                data_list.append(row)
            df = pd.DataFrame(data_list)
            df.to_csv(os.path.join(output_dir, f"{prefix}_hppc.csv"), index=False, encoding='utf-8-sig')

        meta_path = os.path.join(output_dir, f"{prefix}_meta.txt")
        with open(meta_path, 'w', encoding='utf-8') as f:
            f.write("数据集说明\n")
            f.write("=" * 50 + "\n\n")
            for key, value in dataset.get("meta", {}).items():
                f.write(f"{key}: {value}\n")

        print(f"数据集已保存到: {output_dir}")
