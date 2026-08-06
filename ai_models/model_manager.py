import os
from typing import Dict, Optional, List
from .base_model import BaseAIModel
from .unified_transformer import UnifiedTransformerModel


class ModelManager:
    """统一模型管理器"""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._models: Dict[str, BaseAIModel] = {}
        self._model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

    def register_model(self, model_id: str, model: BaseAIModel):
        self._models[model_id] = model

    def get_model(self, model_id: str) -> Optional[BaseAIModel]:
        return self._models.get(model_id)

    def load_model(self, model_id: str) -> bool:
        model = self._models.get(model_id)
        if model is None:
            return False
        if model.is_loaded:
            return True
        return model.load()

    def load_all_models(self) -> Dict[str, bool]:
        results = {}
        for model_id in self._models:
            results[model_id] = self.load_model(model_id)
        return results

    def unload_model(self, model_id: str):
        model = self._models.get(model_id)
        if model is not None:
            model.unload()

    def unload_all(self):
        for model in self._models.values():
            model.unload()

    def get_loaded_models(self) -> List[str]:
        return [mid for mid, m in self._models.items() if m.is_loaded]

    def get_all_models_info(self) -> Dict[str, dict]:
        return {mid: m.get_model_info() for mid, m in self._models.items()}


def init_default_models() -> ModelManager:
    """初始化默认模型 - 使用统一Transformer模型"""
    manager = ModelManager()

    unified_model = UnifiedTransformerModel()
    manager.register_model("unified_transformer", unified_model)

    return manager
