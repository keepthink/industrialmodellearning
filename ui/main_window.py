import sys
import os
from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QTabWidget, QLabel, QStatusBar, QAction, QMessageBox,
                             QApplication, QFileDialog)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QIcon

from ai_models import init_default_models, ModelManager
from devices.battery_device import BatteryDeviceSimulator
from ui.workbenches.production import ProductionWorkbench
from ui.workbenches.lab import LabWorkbench
from ui.workbenches.training import TrainingWorkbench
from ui.widgets import AIModelStatusPanel, DeviceControlPanel
from utils.report_exporter import logger


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model_manager: ModelManager = init_default_models()
        self.device = BatteryDeviceSimulator(num_channels=8)
        self._setup_ui()
        self._setup_menu()
        self._setup_device()
        self._load_models()

    def _setup_ui(self):
        self.setWindowTitle("充放电设备一体化 AI 分析系统 v2.0")
        self.setGeometry(100, 100, 1500, 950)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        left_sidebar = QWidget()
        left_sidebar.setFixedWidth(260)
        left_sidebar.setStyleSheet("background-color: #f5f5f5; border-right: 1px solid #ddd;")
        sidebar_layout = QVBoxLayout(left_sidebar)
        sidebar_layout.setContentsMargins(12, 12, 12, 12)
        sidebar_layout.setSpacing(10)

        logo_label = QLabel("⚡ 电池AI分析平台")
        logo_label.setFont(QFont("Arial", 13, QFont.Bold))
        logo_label.setStyleSheet("color: #1976d2; padding: 8px 0;")
        logo_label.setAlignment(Qt.AlignCenter)
        sidebar_layout.addWidget(logo_label)

        subtitle_label = QLabel("训练 · 导入 · 推理 一体化")
        subtitle_label.setFont(QFont("Arial", 9))
        subtitle_label.setStyleSheet("color: #666; padding-bottom: 8px;")
        subtitle_label.setAlignment(Qt.AlignCenter)
        sidebar_layout.addWidget(subtitle_label)

        self.device_panel = DeviceControlPanel()
        self.device_panel.connect_clicked.connect(self._connect_device)
        self.device_panel.disconnect_clicked.connect(self._disconnect_device)
        self.device_panel.start_all_clicked.connect(self._start_all_channels)
        self.device_panel.stop_all_clicked.connect(self._stop_all_channels)
        sidebar_layout.addWidget(self.device_panel)

        self.model_panel = AIModelStatusPanel()
        sidebar_layout.addWidget(self.model_panel)

        sidebar_layout.addStretch()

        version_label = QLabel("v2.0.0 | 三合一模型≤275KB")
        version_label.setStyleSheet("color: #888; font-size: 10px;")
        version_label.setAlignment(Qt.AlignCenter)
        sidebar_layout.addWidget(version_label)

        main_layout.addWidget(left_sidebar)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.tab_widget = QTabWidget()
        self.tab_widget.setTabPosition(QTabWidget.North)
        self.tab_widget.setStyleSheet("""
            QTabBar::tab {
                padding: 10px 28px;
                font-size: 13px;
                background: #e0e0e0;
                border: none;
                border-bottom: 2px solid transparent;
            }
            QTabBar::tab:selected {
                background: white;
                border-bottom: 2px solid #1976d2;
                color: #1976d2;
                font-weight: bold;
            }
        """)

        self.production_workbench = ProductionWorkbench(self.model_manager, self.device)
        self.lab_workbench = LabWorkbench(self.model_manager, self.device)
        self.training_workbench = TrainingWorkbench(self.model_manager)

        self.tab_widget.addTab(self.production_workbench, "🏭 产线分容工作台")
        self.tab_widget.addTab(self.lab_workbench, "🔬 研发实验室工作台")
        self.tab_widget.addTab(self.training_workbench, "🎓 模型训练工作台")

        right_layout.addWidget(self.tab_widget)

        main_layout.addWidget(right_panel, 1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")

    def _setup_menu(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("文件")

        export_action = QAction("导出数据", self)
        export_action.setShortcut("Ctrl+E")
        file_menu.addAction(export_action)

        file_menu.addSeparator()

        exit_action = QAction("退出", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        model_menu = menubar.addMenu("模型")

        import_capacity_action = QAction("导入容量预测模型 (ONNX)", self)
        import_capacity_action.triggered.connect(lambda: self._import_model("unified_transformer", "capacity"))
        model_menu.addAction(import_capacity_action)

        import_hppc_action = QAction("导入HPPC解析模型 (ONNX)", self)
        import_hppc_action.triggered.connect(lambda: self._import_model("unified_transformer", "hppc"))
        model_menu.addAction(import_hppc_action)

        import_aging_action = QAction("导入异常检测模型 (ONNX)", self)
        import_aging_action.triggered.connect(lambda: self._import_model("unified_transformer", "anomaly"))
        model_menu.addAction(import_aging_action)

        import_unified_action = QAction("导入统一Transformer模型 (ONNX)", self)
        import_unified_action.triggered.connect(lambda: self._import_model("unified_transformer"))
        model_menu.addAction(import_unified_action)

        model_menu.addSeparator()

        load_all_action = QAction("加载全部模型", self)
        load_all_action.triggered.connect(self._load_models)
        model_menu.addAction(load_all_action)

        model_info_action = QAction("模型信息", self)
        model_info_action.triggered.connect(self._show_model_info)
        model_menu.addAction(model_info_action)

        help_menu = menubar.addMenu("帮助")

        usage_action = QAction("使用说明", self)
        usage_action.triggered.connect(self._show_usage)
        help_menu.addAction(usage_action)

        about_action = QAction("关于", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _setup_device(self):
        self.device.data_updated.connect(self._on_device_data)
        self.device.device_connected.connect(self._on_device_connected)
        self.device.channel_state_changed.connect(self._on_channel_state_changed)
        self.device.start()

    def _load_models(self):
        model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
        model_files = [
            "unified_transformer_capacity.onnx",
            "unified_transformer_hppc.onnx",
            "unified_transformer_anomaly.onnx",
            "unified_transformer.onnx",
        ]

        for filename in model_files:
            filepath = os.path.join(model_dir, filename)
            if os.path.exists(filepath):
                model = self.model_manager.get_model("unified_transformer")
                if model and hasattr(model, 'load_from_onnx'):
                    model.load_from_onnx(filepath)
                    self.model_panel.set_model_loaded("unified_transformer", True)
                    logger.info(f"已从ONNX加载模型: {filename}")
                    return

        results = self.model_manager.load_all_models()
        for model_id, loaded in results.items():
            self.model_panel.set_model_loaded(model_id, loaded)

        loaded_count = len(self.model_manager.get_loaded_models())
        total = len(self.model_manager._models)
        self.status_bar.showMessage(f"已加载 {loaded_count}/{total} 个AI模型")

    def _import_model(self, model_id: str, task_type: str = None):
        filepath, _ = QFileDialog.getOpenFileName(
            self, f"导入模型 - {model_id}", "",
            "模型文件 (*.onnx *.pt);;ONNX模型 (*.onnx);;PyTorch模型 (*.pt);;所有文件 (*.*)"
        )
        if not filepath:
            return

        model = self.model_manager.get_model(model_id)
        if not model:
            QMessageBox.warning(self, "提示", "模型不存在")
            return

        success = False
        source_type = ""

        if filepath.endswith('.onnx'):
            if hasattr(model, 'load_from_onnx'):
                success = model.load_from_onnx(filepath)
                source_type = "ONNX"
        elif filepath.endswith('.pt'):
            if hasattr(model, 'load_from_torch'):
                success = model.load_from_torch(filepath)
                source_type = "PyTorch"
            else:
                QMessageBox.warning(self, "提示", "该模型暂不支持PyTorch模型导入")
                return

        if success:
            self.model_panel.set_model_loaded(model_id, True)
            task_desc = f" ({task_type})" if task_type else ""
            self.status_bar.showMessage(f"模型 {model_id}{task_desc} 导入成功")
            QMessageBox.information(self, "导入成功",
                                    f"模型导入成功！\n\n文件: {filepath}\n"
                                    f"模型来源: {source_type}")
            logger.info(f"模型 {model_id} 从 {filepath} 导入 ({source_type})")
        else:
            QMessageBox.warning(self, "导入失败", "模型导入失败，请检查文件格式和完整性")

    def _connect_device(self):
        self.device.connect_device()
        self.device.set_mode("cc_charge")

    def _disconnect_device(self):
        self.device.stop_all()
        self.device.disconnect_device()

    def _start_all_channels(self):
        current_idx = self.tab_widget.currentIndex()
        if current_idx == 0:
            self.device.set_mode("cc_charge")
        elif current_idx == 1:
            self.device.set_mode("hppc")
        else:
            self.device.set_mode("cc_charge")
        self.device.start_all()

    def _stop_all_channels(self):
        self.device.stop_all()

    def _on_device_data(self, channel_id: int, data: dict):
        pass

    def _on_device_connected(self, connected: bool):
        self.device_panel.set_connected(connected)
        if connected:
            self.status_bar.showMessage("设备已连接 - 8通道就绪")
        else:
            self.status_bar.showMessage("设备已断开")

    def _on_channel_state_changed(self, channel_id: int, running: bool):
        pass

    def _show_model_info(self):
        info = self.model_manager.get_all_models_info()
        msg = "AI 模型信息\n" + "=" * 40 + "\n\n"
        for mid, m_info in info.items():
            msg += f"■ {m_info['name']}\n"
            msg += f"   架构: {m_info['architecture']}\n"
            msg += f"   参数: {m_info['params']}\n"
            msg += f"   体积: {m_info['model_size']}\n"
            msg += f"   状态: {'✓ 已加载' if m_info['is_loaded'] else '✗ 未加载'}\n"
            msg += f"   来源: {m_info.get('model_source', '未知')}\n"
            msg += f"   推理次数: {m_info['inference_count']}\n\n"
        QMessageBox.information(self, "模型信息", msg)

    def _show_usage(self):
        usage_text = """
充放电设备一体化 AI 分析系统 - 使用说明

【系统概述】
本系统采用统一时序Transformer架构，一个模型支持三种任务：
- 容量预测（电芯分容容量缺陷预测）
- HPPC解析（HPPC脉冲自动解析）  
- 异常检测（电芯老化异常安全预警）

【三大工作台】

1. 🏭 产线分容工作台
   功能: 电芯分容容量预测 + 缺陷分类
   操作:
     (1) 点击「连接设备」启动模拟设备
     (2) 点击「启动全部」开始8通道充电
     (3) 选择通道后点击「执行容量预测」
     (4) 或点击「批量预测全部通道」
     (5) 点击「导出分容报表」生成Excel报告
   输出参数:
     - 预测容量(Ah): 电芯实际容量预测值
     - DCR(Ω): 直流内阻，反映电芯健康状况
     - SOH(%): 健康状态百分比
     - 缺陷类型: A级良品 / 微短路次品 / 极耳虚焊次品
     - 良品率: 模型判断为良品的概率

2. 🔬 研发实验室工作台
   功能: HPPC脉冲解析 + 老化异常预警
   操作:
     (1) 连接设备，启动HPPC模式
     (2) 选择通道，点击「解析当前通道HPPC」
     (3) 点击「执行异常检测」进行老化评估
     (4) 可调节报警阈值和自动停机开关
     (5) 导出HPPC报告和异常记录
   HPPC输出:
     - 脉冲间隔: 每个电流脉冲的起止位置
     - DCR(Ω): 直流内阻
     - 极化电压(V): 脉冲后的电压恢复量
     - 峰值功率(W): 脉冲期间的最大功率
   异常检测输出:
     - 重构误差: 输入与模型重建的差异
     - 异常分数: 相对于阈值的异常程度
     - 是否异常: 布尔判定结果

3. 🎓 模型训练工作台
   功能: 数据集生成 + 模型训练 + 模型导出
   操作:
     (1) 选择要训练的任务类型（容量预测/HPPC解析/异常检测）
     (2) 生成数据: 点击「生成模拟训练数据」或「从CSV加载数据」
     (3) 调整训练参数（见下方详细说明）
     (4) 点击「开始训练」实时查看损失曲线
     (5) 训练完成自动导出 .pt + .onnx 模型

【训练参数详解】

  数据准备参数:
    - 样本数量: 训练数据集的总样本数
        建议: 容量预测 500-2000, HPPC 200-800, 异常检测 300-1000
        样本越多泛化能力越强，但训练时间更长
    - 随机种子: 控制数据生成的随机数种子
        相同种子生成相同数据，便于复现实验结果
        不同种子生成不同数据分布，用于交叉验证

  训练参数:
    - 训练轮次 (Epochs): 完整遍历训练集的次数
        太少 → 欠拟合，模型没有充分学习
        太多 → 过拟合，在训练集上很好但泛化差
        建议值: 20-100，观察验证损失不再下降即可停止
        早停: 当验证损失连续5轮不下降时自动停止

    - 批次大小 (Batch Size): 每次迭代同时训练的样本数
        影响: 越大训练越稳定，但占用内存越多
        建议值: 16-128，根据内存大小调整
        小批次: 泛化更好，但训练更慢，波动更大
        大批次: 训练更快更稳定，但可能陷入局部最优

    - 学习率 (Learning Rate): 每次参数更新的步长大小
        太大 → 训练不稳定，损失震荡甚至发散
        太小 → 收敛速度极慢，训练时间长
        建议值: 0.001 (1e-3) 是很好的起点
        可调整范围: 0.0001 ~ 0.01
        学习率调度: 训练过程中自动衰减，逐步降低学习率

  训练监控指标:
    - 训练损失 (Train Loss): 模型在训练集上的误差
        持续下降说明模型在学习
        趋于平稳说明模型收敛
    - 验证损失 (Val Loss): 模型在验证集上的误差
        用于评估模型泛化能力
        验证损失上升说明过拟合
    - 训练准确率 (Train Acc): 训练集上的分类准确率
    - 验证准确率 (Val Acc): 验证集上的分类准确率
        验证准确率才是真正的模型性能指标

  数据集划分:
    - 训练集 (Train Set): 占70%，用于模型参数更新
    - 验证集 (Val Set): 占30%，用于监控过拟合和早停
    - 从CSV加载数据时，自动按7:3随机划分
    - 异常检测任务特殊: 训练只用正常样本，验证包含正常+异常

【数据格式说明】
  输入特征: [电流I(A), 电压V(V), 温度T(°C)]
  输入形状: [batch, 3, seq_len]
  
  容量预测: 输入前128点 → 输出容量/内阻/SOH/分类
  HPPC解析: 输入512点 → 输出脉冲掩码 + DCR计算
  异常检测: 输入256点 → 输出重构误差 + 异常判定

  CSV数据格式（支持两种）:
    格式1 - 长表格式（推荐）:
      sample_id, step, current, voltage, temperature, [标签列...]
      每个样本多行，用sample_id区分
      示例:
        sample_0000, 0, 0.5, 3.2, 25.0, 2.45, 0.003, 0.95, 0
        sample_0000, 1, 0.51, 3.21, 25.1, 2.45, 0.003, 0.95, 0
        ...
      容量预测标签列: capacity, dcr, soh, defect_class
      HPPC标签列: pulse_label (每步的0/1标记)
      异常检测: 无需标签，只用时序数据

    格式2 - 宽表格式:
      每行一个样本，前N*3列为特征，后几列为标签
      特征列顺序: current_0, current_1, ..., voltage_0, ..., temperature_0, ...
      适合处理已经向量化的数据

  可点击「生成CSV格式示例」生成参考模板

【模型架构】
  统一Transformer模型:
  - 输入投影层: 将3通道时序数据投影到64维特征空间
  - 正弦位置编码: 为时序数据添加位置信息
  - Transformer编码器: 3层，4头注意力，128隐层
  - 多任务头: 容量回归头 + HPPC分割头 + 异常检测头
  - 参数总量: 约118K，模型体积: 约150KB

【模型文件说明】
  训练后模型自动保存在 models/ 目录:
  - unified_transformer_*.pt: PyTorch格式模型，可继续训练
      包含完整的模型参数，可以用torch.load()加载
      适合继续微调、迁移学习
  - unified_transformer_*.onnx: ONNX格式模型，用于部署推理
      跨平台、跨语言，不依赖PyTorch
      体积更小，推理更快，适合生产环境
  
  模型导入:
    通过「模型 → 导入模型」菜单加载外部模型
    支持两种格式:
      1. .onnx 格式 - 使用ONNX Runtime推理
      2. .pt 格式 - 使用PyTorch推理（需安装torch）
    导入后自动应用到对应的工作台

【训练数据准备建议】
  容量预测数据:
    - 正样本: 正常电芯充电曲线 (约70%)
    - 负样本: 微短路、极耳虚焊等缺陷电芯 (约30%)
    - 标签需要真实测量值: 容量、DCR、SOH、缺陷类别
    - 数据量: 建议至少200条，1000条以上效果较好
  
  HPPC解析数据:
    - HPPC测试曲线（电流脉冲序列）
    - 标签: 脉冲区间掩码（0=静置, 1=脉冲）
    - 需要准确的脉冲起止点标注
    - 数据量: 建议100条以上
  
  异常检测数据:
    - 训练集: 仅正常老化曲线（无异常样本）
    - 验证集: 正常 + 异常老化曲线
    - 通过重构误差的分布区分异常
    - 数据量: 正常样本越多越好，异常样本用于调阈值

【硬件要求】
  - 训练: 推荐i5以上CPU，8G以上内存
  - 推理: 普通i3工控机即可运行
  - 4G内存，无独立显卡要求
  - Windows 10/11 工业版
  - 纯CPU推理，单次推理 < 5ms
"""
        QMessageBox.information(self, "使用说明", usage_text)

    def _show_about(self):
        QMessageBox.about(
            self,
            "关于",
            "充放电设备一体化 AI 分析系统 v2.0\n\n"
            "配套蓝电/新威/Arbin电池测试仪的Windows工业软件\n"
            "集模型训练、模型导入、推理应用于一体\n\n"
            "统一Transformer模型架构:\n"
            "• 容量预测 - 电芯分容容量缺陷预测\n"
            "• HPPC解析 - HPPC脉冲自动解析\n"
            "• 异常检测 - 电芯老化异常安全预警\n\n"
            "模型参数: ~100K | 模型体积: ~150KB\n"
            "纯CPU推理 | 无GPU依赖 | 支持ONNX导入导出"
        )

    def closeEvent(self, event):
        self.device.stop_thread()
        self.model_manager.unload_all()
        event.accept()
