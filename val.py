import warnings
warnings.filterwarnings('ignore')
import os
import numpy as np
from prettytable import PrettyTable
from ultralytics import YOLO
from ultralytics.utils.torch_utils import model_info

def get_weight_size(path):
    stats = os.stat(path)
    return f'{stats.st_size / 1024 / 1024:.1f}'

if __name__ == '__main__':
    model_path = '/media/hipeson/9baedda4-f061-4c3e-9897-63b07862cdde/hipeson/cxl/YOLOv11/runs/train/yolov8s-public/weights/best.pt'
    model = YOLO(model_path)
    result = model.val(data='/media/hipeson/9baedda4-f061-4c3e-9897-63b07862cdde/hipeson/cxl/ultralytics-yolo11-main/CottonWeedDet12/data.yaml',
                      split='val',
                      imgsz=640,
                      iou=0.4,
                      batch=1,
                      project='runs/val',
                      name='weed-yolo-public')

    if model.task == 'detect':
        model_names = list(result.names.values())

        # 获取所有类别的索引
        all_indices = list(range(len(model_names)))
        # 获取非SM类别的索引（仅用于关键点）
        kpt_filtered_indices = [i for i, name in enumerate(model_names) if name != "SM"]

        preprocess_time_per_image = result.speed['preprocess']
        inference_time_per_image = result.speed['inference']
        postprocess_time_per_image = result.speed['postprocess']
        all_time_per_image = preprocess_time_per_image + inference_time_per_image + postprocess_time_per_image

        n_l, n_p, n_g, flops = model_info(model.model)

        print('-'*20 + '论文上的数据以以下结果为准' + '-'*20)
        print('-'*20 + '论文上的数据以以下结果为准' + '-'*20)
        print('-'*20 + '论文上的数据以以下结果为准' + '-'*20)

        model_info_table = PrettyTable()
        model_info_table.title = "Model Info"
        model_info_table.field_names = ["GFLOPs", "Parameters", "前处理时间/一张图", "推理时间/一张图", "后处理时间/一张图", "FPS(前处理+模型推理+后处理)", "FPS(推理)", "Model File Size"]
        model_info_table.add_row([f'{flops:.1f}', f'{n_p:,}', 
                                f'{preprocess_time_per_image / 1000:.6f}s', f'{inference_time_per_image / 1000:.6f}s', 
                                f'{postprocess_time_per_image / 1000:.6f}s', f'{1000 / all_time_per_image:.2f}', 
                                f'{1000 / inference_time_per_image:.2f}', f'{get_weight_size(model_path)}MB'])
        print(model_info_table)

        # 目标检测指标表格 - 保留所有类别包括SM
        model_metrice_table = PrettyTable()
        model_metrice_table.title = "Detection Metrics"
        model_metrice_table.field_names = ["Class Name", "Precision", "Recall", "F1-Score", "mAP50", "mAP75", "mAP50-95"]

        for idx in all_indices:
            cls_name = model_names[idx]
            model_metrice_table.add_row([
                cls_name, 
                f"{result.box.p[idx]:.4f}", 
                f"{result.box.r[idx]:.4f}", 
                f"{result.box.f1[idx]:.4f}", 
                f"{result.box.ap50[idx]:.4f}", 
                f"{result.box.all_ap[idx, 5]:.4f}",
                f"{result.box.ap[idx]:.4f}"
            ])

        # 计算所有类别的平均指标（包括SM）
        model_metrice_table.add_row([
            "all(平均数据)", 
            f"{result.results_dict['metrics/precision(B)']:.4f}", 
            f"{result.results_dict['metrics/recall(B)']:.4f}", 
            f"{np.mean(result.box.f1):.4f}", 
            f"{result.results_dict['metrics/mAP50(B)']:.4f}", 
            f"{np.mean(result.box.all_ap[:, 5]):.4f}",
            f"{result.results_dict['metrics/mAP50-95(B)']:.4f}"
        ])
        print(model_metrice_table)

        # 关键点检测指标表格 - 去除SM类
        if hasattr(result, 'pose'):
            kpt_metrice_table = PrettyTable()
            kpt_metrice_table.title = "Keypoint Metrics (SM class excluded)"
            kpt_metrice_table.field_names = ["Class Name", "Precision", "Recall", "F1-Score", "mAP50", "mAP75", "mAP50-95"]

            # 只添加非SM类别的关键点结果
            for idx in kpt_filtered_indices:
                cls_name = model_names[idx]
                kpt_metrice_table.add_row([
                    cls_name, 
                    f"{result.pose.p[idx]:.4f}", 
                    f"{result.pose.r[idx]:.4f}", 
                    f"{result.pose.f1[idx]:.4f}", 
                    f"{result.pose.ap50[idx]:.4f}", 
                    f"{result.pose.all_ap[idx, 5]:.4f}",
                    f"{result.pose.ap[idx]:.4f}"
                ])

            # 计算非SM类别的关键点平均指标
            if kpt_filtered_indices:  # 确保有非SM类别
                avg_kpt_precision = np.mean([result.pose.p[i] for i in kpt_filtered_indices])
                avg_kpt_recall = np.mean([result.pose.r[i] for i in kpt_filtered_indices])
                avg_kpt_f1 = np.mean([result.pose.f1[i] for i in kpt_filtered_indices])
                avg_kpt_ap50 = np.mean([result.pose.ap50[i] for i in kpt_filtered_indices])
                avg_kpt_ap75 = np.mean([result.pose.all_ap[i, 5] for i in kpt_filtered_indices])
                avg_kpt_ap = np.mean([result.pose.ap[i] for i in kpt_filtered_indices])

                kpt_metrice_table.add_row([
                    "all(平均数据)", 
                    f"{avg_kpt_precision:.4f}", 
                    f"{avg_kpt_recall:.4f}", 
                    f"{avg_kpt_f1:.4f}", 
                    f"{avg_kpt_ap50:.4f}", 
                    f"{avg_kpt_ap75:.4f}",
                    f"{avg_kpt_ap:.4f}"
                ])
            print(kpt_metrice_table)

        with open(result.save_dir / 'paper_data.txt', 'w+') as f:
            f.write(str(model_info_table))
            f.write('\n')
            f.write(str(model_metrice_table))
            if hasattr(result, 'pose'):
                f.write('\n')
                f.write(str(kpt_metrice_table))

        print('-'*20, f'结果已保存至{result.save_dir}/paper_data.txt...', '-'*20)