import numpy as np
import pandas as pd
from typing import Tuple, Dict
import os


class CSVDataLoader:
    """CSV数据加载器，支持从CSV文件加载训练数据"""

    @staticmethod
    def load_capacity_data(csv_path: str) -> Dict[str, np.ndarray]:
        """
        加载容量预测数据集

        CSV格式:
        - 前seq_len*3列为时序数据（电流、电压、温度交替或分组）
        - 最后4列为标签：capacity, dcr, soh, defect_class

        支持两种格式:
        格式1 (宽表): 每行一个样本，列名如 I_0, V_0, T_0, I_1, V_1, T_1...
        格式2 (长表): 每个样本多行，第一列为sample_id，每行为一个时间步
        """
        df = pd.read_csv(csv_path)

        has_wide_cols = any(c.startswith('I_') or c.startswith('V_') or c.startswith('T_')
                          for c in df.columns)
        has_sample_id = 'sample_id' in df.columns

        if has_wide_cols:
            return CSVDataLoader._load_wide_format(df, task='capacity')
        elif has_sample_id:
            return CSVDataLoader._load_long_format(df, task='capacity')
        else:
            return CSVDataLoader._load_wide_format(df, task='capacity')

    @staticmethod
    def load_hppc_data(csv_path: str) -> Dict[str, np.ndarray]:
        """加载HPPC解析数据集"""
        df = pd.read_csv(csv_path)

        has_wide_cols = any(c.startswith('I_') or c.startswith('V_') or c.startswith('T_')
                          for c in df.columns)
        has_sample_id = 'sample_id' in df.columns

        if has_wide_cols:
            return CSVDataLoader._load_wide_format(df, task='hppc')
        elif has_sample_id:
            return CSVDataLoader._load_long_format(df, task='hppc')
        else:
            return CSVDataLoader._load_wide_format(df, task='hppc')

    @staticmethod
    def load_anomaly_data(csv_path: str) -> Dict[str, np.ndarray]:
        """加载异常检测数据集"""
        df = pd.read_csv(csv_path)

        has_wide_cols = any(c.startswith('I_') or c.startswith('V_') or c.startswith('T_')
                          for c in df.columns)
        has_sample_id = 'sample_id' in df.columns

        if has_wide_cols:
            return CSVDataLoader._load_wide_format(df, task='anomaly')
        elif has_sample_id:
            return CSVDataLoader._load_long_format(df, task='anomaly')
        else:
            return CSVDataLoader._load_wide_format(df, task='anomaly')

    @staticmethod
    def _load_wide_format(df: pd.DataFrame, task: str) -> Dict[str, np.ndarray]:
        """加载宽表格式（每行一个样本）"""
        label_cols = []
        if task == 'capacity':
            possible_labels = ['capacity', 'dcr', 'soh', 'defect_class',
                               'capacity_Ah', 'dcr_Ohm', 'sample_id']
            label_cols = [c for c in df.columns if c.lower() in [l.lower() for l in possible_labels]]
        elif task == 'hppc':
            label_cols = []
            for col in df.columns:
                if col.startswith('pulse_') or col.startswith('label_'):
                    label_cols.append(col)
            if not label_cols:
                label_cols = [c for c in df.columns if 'mask' in c.lower() or 'label' in c.lower()]

        feature_cols = [c for c in df.columns if c not in label_cols]

        i_cols = [c for c in feature_cols if c.startswith('I_') or c.lower().startswith('current_')]
        v_cols = [c for c in feature_cols if c.startswith('V_') or c.lower().startswith('voltage_')]
        t_cols = [c for c in feature_cols if c.startswith('T_') or c.lower().startswith('temperature_')]

        if i_cols and v_cols and t_cols:
            seq_len = len(i_cols)
            X = np.zeros((len(df), 3, seq_len), dtype=np.float32)
            for j in range(seq_len):
                X[:, 0, j] = df[i_cols[j]].values
                X[:, 1, j] = df[v_cols[j]].values
                X[:, 2, j] = df[t_cols[j]].values
        else:
            n_features = len(feature_cols)
            seq_len = n_features // 3
            X = df[feature_cols].values.reshape(-1, 3, seq_len).astype(np.float32)

        result = {"X": X}

        if task == 'capacity':
            cap_col = 'capacity_Ah' if 'capacity_Ah' in df.columns else 'capacity'
            dcr_col = 'dcr_Ohm' if 'dcr_Ohm' in df.columns else 'dcr'
            soh_col = 'soh'
            cls_col = 'defect_class'

            y_reg = np.column_stack([
                df[cap_col].values.astype(np.float32),
                df[dcr_col].values.astype(np.float32),
                df[soh_col].values.astype(np.float32),
            ])
            y_cls = df[cls_col].values.astype(np.int64)
            result["y_reg"] = y_reg
            result["y_cls"] = y_cls
            result["meta"] = {
                "n_samples": len(X),
                "seq_len": seq_len,
                "class_distribution": {
                    "良品(A级)": int(np.sum(y_cls == 0)),
                    "微短路次品": int(np.sum(y_cls == 1)),
                    "极耳虚焊次品": int(np.sum(y_cls == 2)),
                }
            }
        elif task == 'hppc':
            pulse_cols = [c for c in df.columns if c.startswith('pulse_')]
            if pulse_cols:
                y = df[pulse_cols].values.astype(np.float32)
                result["y"] = y
            elif label_cols:
                y = df[label_cols].values.astype(np.float32)
                result["y"] = y
            else:
                result["y"] = np.zeros((len(X), seq_len), dtype=np.float32)
            result["meta"] = {"n_samples": len(X), "seq_len": seq_len}
        elif task == 'anomaly':
            n_train = int(len(X) * 0.7)
            result["X_train"] = X[:n_train]
            result["X_test_normal"] = X[n_train:]
            result["X_test_anomaly"] = X[:n_train // 10]
            result["meta"] = {
                "n_train_normal": n_train,
                "n_test_normal": len(X) - n_train,
                "n_test_anomaly": n_train // 10,
            }

        return result

    @staticmethod
    def _load_long_format(df: pd.DataFrame, task: str) -> Dict[str, np.ndarray]:
        """加载长表格式（每个样本多行）"""
        samples = df.groupby('sample_id')
        sample_ids = list(samples.groups.keys())
        n_samples = len(sample_ids)

        first_sample = samples.get_group(sample_ids[0])
        seq_len = len(first_sample)

        value_cols = [c for c in first_sample.columns if c not in ['sample_id', 'step', 'time', 'pulse_label', 'defect_class', 'capacity', 'dcr', 'soh']]
        if len(value_cols) == 0:
            value_cols = ['current', 'voltage', 'temperature']

        X = np.zeros((n_samples, 3, seq_len), dtype=np.float32)
        y_reg_list = []
        y_cls_list = []
        y_mask_list = []

        for i, sid in enumerate(sample_ids):
            sample_df = samples.get_group(sid)
            for j, col in enumerate(value_cols[:3]):
                if col in sample_df.columns:
                    X[i, j, :] = sample_df[col].values[:seq_len]

            if task == 'capacity':
                if 'capacity' in sample_df.columns:
                    y_reg_list.append([
                        sample_df['capacity'].iloc[0],
                        sample_df['dcr'].iloc[0] if 'dcr' in sample_df.columns else 0.003,
                        sample_df['soh'].iloc[0] if 'soh' in sample_df.columns else 0.95,
                    ])
                if 'defect_class' in sample_df.columns:
                    y_cls_list.append(int(sample_df['defect_class'].iloc[0]))
                elif 'label' in sample_df.columns:
                    y_cls_list.append(int(sample_df['label'].iloc[0]))

            if task == 'hppc' and 'pulse_label' in sample_df.columns:
                y_mask_list.append(sample_df['pulse_label'].values[:seq_len])

        result = {"X": X}

        if task == 'capacity':
            if y_reg_list:
                result["y_reg"] = np.array(y_reg_list, dtype=np.float32)
            else:
                result["y_reg"] = np.zeros((n_samples, 3), dtype=np.float32)
            if y_cls_list:
                result["y_cls"] = np.array(y_cls_list, dtype=np.int64)
            else:
                result["y_cls"] = np.zeros(n_samples, dtype=np.int64)
            result["meta"] = {
                "n_samples": n_samples,
                "seq_len": seq_len,
                "class_distribution": {
                    "良品(A级)": int(np.sum(result["y_cls"] == 0)),
                    "微短路次品": int(np.sum(result["y_cls"] == 1)),
                    "极耳虚焊次品": int(np.sum(result["y_cls"] == 2)),
                }
            }
        elif task == 'hppc':
            if y_mask_list:
                result["y"] = np.array(y_mask_list, dtype=np.float32)
            else:
                result["y"] = np.zeros((n_samples, seq_len), dtype=np.float32)
            result["meta"] = {"n_samples": n_samples, "seq_len": seq_len}
        elif task == 'anomaly':
            n_train = int(n_samples * 0.7)
            result["X_train"] = X[:n_train]
            result["X_test_normal"] = X[n_train:]
            result["X_test_anomaly"] = X[:n_train // 10]
            result["meta"] = {
                "n_train_normal": n_train,
                "n_test_normal": n_samples - n_train,
                "n_test_anomaly": n_train // 10,
            }

        return result

    @staticmethod
    def save_sample_csv(output_dir: str, task: str = 'capacity', n_samples: int = 10):
        """生成示例CSV文件，帮助用户理解格式"""
        os.makedirs(output_dir, exist_ok=True)

        if task == 'capacity':
            data = {
                'sample_id': [],
                'step': [],
                'current': [],
                'voltage': [],
                'temperature': [],
                'capacity': [],
                'dcr': [],
                'soh': [],
                'defect_class': [],
            }

            seq_len = 128
            for i in range(n_samples):
                defect_cls = 0 if i < n_samples * 0.8 else (1 if i < n_samples * 0.9 else 2)
                for j in range(seq_len):
                    data['sample_id'].append(f'sample_{i:04d}')
                    data['step'].append(j)
                    data['current'].append(0.5 + np.random.randn() * 0.05)
                    data['voltage'].append(3.2 + j * 0.002 + np.random.randn() * 0.01)
                    data['temperature'].append(25 + np.random.randn() * 0.5)
                    data['capacity'].append(2.45 if defect_cls == 0 else (2.3 if defect_cls == 1 else 2.2))
                    data['dcr'].append(0.003 if defect_cls == 0 else (0.005 if defect_cls == 1 else 0.006))
                    data['soh'].append(0.95 if defect_cls == 0 else (0.85 if defect_cls == 1 else 0.80))
                    data['defect_class'].append(defect_cls)

            df = pd.DataFrame(data)
            filepath = os.path.join(output_dir, 'capacity_sample.csv')
            df.to_csv(filepath, index=False)
            return filepath

        elif task == 'hppc':
            data = {
                'sample_id': [],
                'step': [],
                'current': [],
                'voltage': [],
                'temperature': [],
                'pulse_label': [],
            }

            seq_len = 512
            for i in range(n_samples):
                pulse_positions = [50, 150, 250, 350, 450]
                pulse_len = 20
                for j in range(seq_len):
                    data['sample_id'].append(f'sample_{i:04d}')
                    data['step'].append(j)

                    is_pulse = any(p <= j < p + pulse_len for p in pulse_positions)
                    if is_pulse:
                        data['current'].append(5.0 + np.random.randn() * 0.2)
                        data['voltage'].append(3.2 + np.random.randn() * 0.02)
                    else:
                        data['current'].append(0.0 + np.random.randn() * 0.01)
                        data['voltage'].append(3.25 + np.random.randn() * 0.005)

                    data['temperature'].append(25 + np.random.randn() * 0.3)
                    data['pulse_label'].append(1 if is_pulse else 0)

            df = pd.DataFrame(data)
            filepath = os.path.join(output_dir, 'hppc_sample.csv')
            df.to_csv(filepath, index=False)
            return filepath

        else:
            data = {
                'sample_id': [],
                'step': [],
                'current': [],
                'voltage': [],
                'temperature': [],
            }

            seq_len = 256
            for i in range(n_samples):
                is_anomaly = i >= n_samples * 0.8
                for j in range(seq_len):
                    data['sample_id'].append(f'sample_{i:04d}')
                    data['step'].append(j)
                    if is_anomaly:
                        data['current'].append(0.5 + np.random.randn() * 0.15)
                        data['voltage'].append(3.2 + np.random.randn() * 0.05)
                        data['temperature'].append(30 + np.random.randn() * 2.0)
                    else:
                        data['current'].append(0.5 + np.random.randn() * 0.03)
                        data['voltage'].append(3.2 + np.random.randn() * 0.01)
                        data['temperature'].append(25 + np.random.randn() * 0.3)

            df = pd.DataFrame(data)
            filepath = os.path.join(output_dir, 'anomaly_sample.csv')
            df.to_csv(filepath, index=False)
            return filepath

    @staticmethod
    def load_multiple_csv(csv_paths: list, task: str = 'capacity') -> Dict[str, np.ndarray]:
        """
        加载多个CSV文件并合并，要求所有CSV列名格式一致

        Args:
            csv_paths: CSV文件路径列表
            task: 任务类型 ('capacity', 'hppc', 'anomaly')

        Returns:
            合并后的数据集字典
        """
        if not csv_paths:
            raise ValueError("CSV文件列表为空")

        all_dfs = []
        for i, path in enumerate(csv_paths):
            if not os.path.exists(path):
                raise FileNotFoundError(f"文件不存在: {path}")
            df = pd.read_csv(path)
            if 'sample_id' in df.columns:
                df['sample_id'] = df['sample_id'].astype(str) + f'_file{i}'
            all_dfs.append(df)

        merged_df = pd.concat(all_dfs, ignore_index=True)

        has_wide_cols = any(c.startswith('I_') or c.startswith('V_') or c.startswith('T_')
                          for c in merged_df.columns)
        has_sample_id = 'sample_id' in merged_df.columns

        if has_wide_cols:
            if task == 'capacity':
                return CSVDataLoader._load_wide_format(merged_df, task='capacity')
            elif task == 'hppc':
                return CSVDataLoader._load_wide_format(merged_df, task='hppc')
            else:
                return CSVDataLoader._load_wide_format(merged_df, task='anomaly')
        elif has_sample_id:
            if task == 'capacity':
                return CSVDataLoader._load_long_format(merged_df, task='capacity')
            elif task == 'hppc':
                return CSVDataLoader._load_long_format(merged_df, task='hppc')
            else:
                return CSVDataLoader._load_long_format(merged_df, task='anomaly')
        else:
            if task == 'capacity':
                return CSVDataLoader._load_wide_format(merged_df, task='capacity')
            elif task == 'hppc':
                return CSVDataLoader._load_wide_format(merged_df, task='hppc')
            else:
                return CSVDataLoader._load_wide_format(merged_df, task='anomaly')
