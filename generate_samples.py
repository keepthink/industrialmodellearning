import os
import numpy as np
from training import BatteryDataGenerator
from ai_models import UnifiedTransformerModel
from utils.report_exporter import ReportExporter


def generate_capacity_samples():
    """生成容量预测示例数据和报告"""
    generator = BatteryDataGenerator(seed=123)
    dataset = generator.generate_capacity_dataset(n_samples=50, seq_len=128, defect_ratio=0.2)
    
    model = UnifiedTransformerModel()
    model.load()
    
    results = []
    channel_ids = []
    
    for i in range(min(8, len(dataset["X"]))):
        x = dataset["X"][i:i+1]
        result = model.predict(x, task_type='capacity')
        results.append(result)
        channel_ids.append(i)
    
    output_dir = "samples"
    os.makedirs(output_dir, exist_ok=True)
    
    report_path = os.path.join(output_dir, "capacity_report.xlsx")
    ReportExporter.export_capacity_report(report_path, results, channel_ids)
    print(f"容量预测报告已生成: {report_path}")
    
    return results


def generate_hppc_samples():
    """生成HPPC解析示例数据和报告"""
    generator = BatteryDataGenerator(seed=456)
    dataset = generator.generate_hppc_dataset(n_samples=10, seq_len=512)
    
    model = UnifiedTransformerModel()
    model.load()
    
    x = dataset["X"][0:1]
    result = model.predict(x, task_type='hppc')
    
    output_dir = "samples"
    os.makedirs(output_dir, exist_ok=True)
    
    report_path = os.path.join(output_dir, "hppc_report.xlsx")
    ReportExporter.export_hppc_report(
        report_path,
        result["pulse_intervals"],
        result["dcr_values"],
        result["polarization_voltage"],
        result["peak_power"]
    )
    print(f"HPPC解析报告已生成: {report_path}")
    
    return result


def generate_anomaly_samples():
    """生成异常检测示例数据和报告"""
    generator = BatteryDataGenerator(seed=789)
    dataset = generator.generate_anomaly_dataset(n_normal=50, n_anomaly=10, seq_len=256)
    
    model = UnifiedTransformerModel()
    model.load()
    
    anomaly_log = []
    X_test = dataset["X_test"]
    y_test = dataset["y_test"]
    
    for i in range(min(10, len(X_test))):
        x = X_test[i:i+1]
        is_anomaly = bool(y_test[i])
        
        result = model.predict(x, task_type='anomaly')
        
        anomaly_log.append({
            "通道": (i % 8) + 1,
            "循环次数": i + 1,
            "重构误差": round(result["reconstruction_error"][0], 4),
            "异常分数": round(result["anomaly_score"][0], 2),
            "状态": "异常" if is_anomaly else "正常",
            "处理": "自动停机" if is_anomaly else "正常运行"
        })
    
    output_dir = "samples"
    os.makedirs(output_dir, exist_ok=True)
    
    report_path = os.path.join(output_dir, "anomaly_report.xlsx")
    ReportExporter.export_anomaly_report(report_path, anomaly_log)
    print(f"异常检测报告已生成: {report_path}")
    
    return anomaly_log


def print_sample_results():
    """打印示例结果摘要"""
    print("\n" + "="*60)
    print("充放电AI分析系统 - 示例数据生成")
    print("="*60)
    
    print("\n--- 容量预测示例 ---")
    cap_results = generate_capacity_samples()
    for i, r in enumerate(cap_results[:3]):
        print(f"\n通道 {i+1}:")
        print(f"  预测容量: {r['capacity'][0]:.3f} Ah")
        print(f"  DCR: {r['dcr'][0]:.5f} Ω")
        print(f"  SOH: {r['soh'][0]*100:.1f}%")
        print(f"  缺陷类型: {r['defect_label'][0]}")
        print(f"  良品率: {r['class_probabilities'][0][0]*100:.1f}%")
    
    print("\n--- HPPC解析示例 ---")
    hppc_result = generate_hppc_samples()
    print(f"检测到脉冲数: {len(hppc_result['pulse_intervals'][0])}")
    for i, (start, end) in enumerate(hppc_result['pulse_intervals'][0][:3]):
        print(f"  脉冲{i+1}: 起点={start}, 终点={end}")
        print(f"    DCR: {hppc_result['dcr_values'][0][i]:.5f} Ω")
        print(f"    峰值功率: {hppc_result['peak_power'][0][i]:.3f} W")
    
    print("\n--- 异常检测示例 ---")
    anomaly_log = generate_anomaly_samples()
    for entry in anomaly_log[:5]:
        status_color = "✗" if entry["状态"] == "异常" else "✓"
        print(f"  循环{entry['循环次数']}: 误差={entry['重构误差']:.4f}, 分数={entry['异常分数']:.2f}, {status_color} {entry['状态']}")
    
    print("\n" + "="*60)
    print("所有报告已保存到 samples/ 目录")
    print("="*60)


if __name__ == "__main__":
    print_sample_results()
