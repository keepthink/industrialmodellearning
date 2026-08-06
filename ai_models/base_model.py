import numpy as np
import os
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod


class BaseAIModel(ABC):
    def __init__(self, model_name: str, model_path: Optional[str] = None):
        self.model_name = model_name
        self.model_path = model_path
        self.is_loaded = False
        self.inference_count = 0

    @abstractmethod
    def load(self) -> bool:
        pass

    @abstractmethod
    def predict(self, input_data: np.ndarray) -> Dict[str, Any]:
        pass

    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        pass

    def unload(self):
        self.is_loaded = False

    def _simulate_inference_time(self, min_ms: float = 1.0, max_ms: float = 5.0):
        import time
        delay = np.random.uniform(min_ms, max_ms) / 1000.0
        time.sleep(delay)
