from .data_generator import BatteryDataGenerator


class TrainConfig:
    """训练配置（不依赖PyTorch）"""

    def __init__(self):
        self.epochs = 40
        self.batch_size = 32
        self.learning_rate = 0.001
        self.weight_decay = 1e-5
        self.device = "cpu"
        self.val_split = 0.2
        self.seed = 42
        self.lr = 0.001
        self.dropout = 0.2
        self.num_layers = 2
        self.nhead = 4
        self.seq_len = 100
        self.pos_encoding_type = 'learnable'


class TrainingHistory:
    """训练历史记录（不依赖PyTorch）"""

    def __init__(self):
        self.train_loss = []
        self.val_loss = []
        self.train_metric = []
        self.val_metric = []

    def to_dict(self):
        return {
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "train_metric": self.train_metric,
            "val_metric": self.val_metric,
        }


HAS_TORCH = False
TimeSeriesTransformer = None
MultiTaskTrainer = None
UnifiedTransformerTrainer = None
TinyCapacityPredictor = None
HPPCPulseSegmenter = None
AnomalyAutoencoder = None
CapacityPredictorTrainer = None
HPPCPulseTrainer = None
AnomalyDetectorTrainer = None


def _check_torch():
    """延迟检查PyTorch是否可用"""
    global HAS_TORCH, TimeSeriesTransformer, MultiTaskTrainer, UnifiedTransformerTrainer
    global TinyCapacityPredictor, HPPCPulseSegmenter, AnomalyAutoencoder
    global CapacityPredictorTrainer, HPPCPulseTrainer, AnomalyDetectorTrainer

    if HAS_TORCH:
        return True

    try:
        import torch
        from .transformer_model import TimeSeriesTransformer as _TST
        from .transformer_model import MultiTaskTrainer as _MTT
        from .torch_models import (
            TinyCapacityPredictor as _TCP,
            HPPCPulseSegmenter as _HPS,
            AnomalyAutoencoder as _AA,
        )
        from .trainer import (
            CapacityPredictorTrainer as _CPT,
            HPPCPulseTrainer as _HPT,
            AnomalyDetectorTrainer as _ADT,
        )

        TimeSeriesTransformer = _TST
        MultiTaskTrainer = _MTT
        UnifiedTransformerTrainer = _MTT
        TinyCapacityPredictor = _TCP
        HPPCPulseSegmenter = _HPS
        AnomalyAutoencoder = _AA
        CapacityPredictorTrainer = _CPT
        HPPCPulseTrainer = _HPT
        AnomalyDetectorTrainer = _ADT
        HAS_TORCH = True
        print(f"[training] PyTorch可用: {torch.__version__}")
        return True
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[training] PyTorch不可用: {type(e).__name__}: {e}")
        HAS_TORCH = False
        return False


def is_torch_available():
    """返回PyTorch是否可用"""
    return _check_torch()


__all__ = [
    "BatteryDataGenerator",
    "TrainConfig",
    "TrainingHistory",
    "is_torch_available",
    "HAS_TORCH",
    "UnifiedTransformerTrainer",
    "TimeSeriesTransformer",
    "MultiTaskTrainer",
]
