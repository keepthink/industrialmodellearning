import os
import logging
from datetime import datetime
from typing import Dict, List, Optional
import pandas as pd
import numpy as np


def get_log_dir() -> str:
    log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


def setup_logger(name: str = "battery_ai") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    log_file = os.path.join(get_log_dir(), f"{name}_{datetime.now().strftime('%Y%m%d')}.log")
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


logger = setup_logger()


class ReportExporter:
    @staticmethod
    def export_capacity_report(filepath: str, results: List[Dict], channel_ids: List[int]):
        data = []
        for ch_id, res in zip(channel_ids, results):
            data.append({
                "通道号": ch_id + 1,
                "预测容量(Ah)": round(res["capacity"][0], 4) if isinstance(res["capacity"], list) else round(res["capacity"], 4),
                "预测DCR(Ω)": round(res["dcr"][0], 6) if isinstance(res["dcr"], list) else round(res["dcr"], 6),
                "预测SOH(%)": round((res["soh"][0] if isinstance(res["soh"], list) else res["soh"]) * 100, 2),
                "缺陷分类": res["defect_label"][0] if isinstance(res["defect_label"], list) else res["defect_label"],
                "良品概率(%)": round((res["class_probabilities"][0][0] if isinstance(res["class_probabilities"], list) else res["class_probabilities"][0]) * 100, 2),
            })

        df = pd.DataFrame(data)
        df.to_excel(filepath, index=False, sheet_name="分容预测结果")
        logger.info(f"分容预测报表已导出: {filepath}")

    @staticmethod
    def export_hppc_report(filepath: str, pulse_intervals: List, dcr_values: List,
                           polarization_values: List, peak_power_values: List):
        data = []
        for i, (interval, dcrs, pols, pps) in enumerate(zip(pulse_intervals, dcr_values,
                                                              polarization_values, peak_power_values)):
            for j, (start, end) in enumerate(interval):
                data.append({
                    "脉冲序号": j + 1,
                    "起始采样点": start,
                    "结束采样点": end,
                    "DCR(Ω)": round(dcrs[j], 6) if j < len(dcrs) else 0,
                    "极化电压(V)": round(pols[j], 4) if j < len(pols) else 0,
                    "峰值功率(W)": round(pps[j], 3) if j < len(pps) else 0,
                })

        df = pd.DataFrame(data)
        df.to_excel(filepath, index=False, sheet_name="HPPC脉冲解析结果")
        logger.info(f"HPPC脉冲解析报表已导出: {filepath}")

    @staticmethod
    def export_anomaly_report(filepath: str, anomaly_log: List[Dict]):
        df = pd.DataFrame(anomaly_log)
        df.to_excel(filepath, index=False, sheet_name="异常预警记录")
        logger.info(f"异常预警报表已导出: {filepath}")

    @staticmethod
    def export_csv_data(filepath: str, time_data: np.ndarray, current_data: np.ndarray,
                        voltage_data: np.ndarray, temp_data: np.ndarray):
        df = pd.DataFrame({
            "时间(s)": time_data,
            "电流(A)": current_data,
            "电压(V)": voltage_data,
            "温度(°C)": temp_data
        })
        df.to_csv(filepath, index=False, encoding='utf-8-sig')
        logger.info(f"CSV数据已导出: {filepath}")
