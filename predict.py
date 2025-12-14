import cv2
import numpy as np
from ultralytics import YOLO
import os
from pathlib import Path
import argparse

class YOLOPredictor:
    def __init__(self, model_path, yaml_path=None):
        """
        初始化YOLO预测器
        Args:
            model_path: 训练好的模型路径 (.pt文件)
            yaml_path: 数据集配置文件路径 (可选)
        """
        self.model = YOLO(model_path)
        
        # 根据您的yaml配置定义类别名称和颜色
        self.class_names = {
            0: "SMB",      # 第一类 (根据配置)
            1: "Am",      # 第二类
            2: "Por",     # 第三类
            3: "Co",      # 第四类
            4: "Poa",     # 第五类
            5: "Eu",      # 第六类
            #6: "other weed"  # 第七类
        }
        
        # 为每个类别定义不同的颜色 (BGR格式)
        self.class_colors = {
            0: (255, 0, 0),      # SM - 蓝色
            1: (0, 255, 0),      # Am - 绿色
            2: (0, 0, 255),      # Por - 红色
            3: (255, 255, 0),    # Co - 青色
            4: (255, 0, 255),    # Poa - 品红色
            5: (0, 255, 255),    # Eu - 黄色
            #6: (128, 128, 128)   # other weed - 灰色
        }
        
        # 关键点颜色 (红色)
        self.keypoint_color = (0, 0, 255)  # BGR格式的红色
        self.keypoint_radius = 6  # 增大关键点半径
        
        # 过滤的类别 (SM类别，索引为0)
        self.filtered_keypoint_classes = [0]  # SM类别的关键点将被过滤
        
        # 文本显示参数
        self.font_scale = 1.0      # 增大字体大小
        self.font_thickness = 2    # 增加字体粗细
        self.text_padding = 8      # 文字边距
        
    def predict_image(self, image_path, conf_threshold=0.25, iou_threshold=0.45, 
                     save_result=True, output_dir="predictions"):
        """
        对单张图片进行预测
        Args:
            image_path: 输入图片路径
            conf_threshold: 置信度阈值
            iou_threshold: NMS的IoU阈值
            save_result: 是否保存结果
            output_dir: 输出目录
        """
        # 读取图片
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"无法读取图片: {image_path}")
            return None
            
        original_image = image.copy()
        
        # 进行预测
        results = self.model.predict(
            source=image,
            conf=conf_threshold,
            iou=iou_threshold,
            save=False,
            verbose=False
        )
        
        # 处理预测结果
        if len(results) > 0:
            result = results[0]
            
            # 绘制检测框
            if result.boxes is not None:
                self._draw_boxes(image, result.boxes)
            
            # 绘制关键点 (如果存在)
            if hasattr(result, 'keypoints') and result.keypoints is not None:
                self._draw_keypoints(image, result.keypoints, result.boxes)
        
        # 保存结果
        if save_result:
            os.makedirs(output_dir, exist_ok=True)
            filename = Path(image_path).stem + "_predicted.jpg"
            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, image)
            print(f"预测结果已保存: {output_path}")
            
            # 同时保存原图对比
            comparison_path = os.path.join(output_dir, Path(image_path).stem + "_comparison.jpg")
            comparison = np.hstack([original_image, image])
            cv2.imwrite(comparison_path, comparison)
            print(f"对比图已保存: {comparison_path}")
        
        return image, results
    
    def _draw_boxes(self, image, boxes):
        """绘制检测框和增大的类别标签"""
        for box in boxes:
            # 获取坐标和类别信息
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            # 获取类别名称和颜色
            class_name = self.class_names.get(cls, f"Class_{cls}")
            color = self.class_colors.get(cls, (255, 255, 255))
            
            # 绘制检测框 - 加粗边框
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
            
            # 准备标签文本
            label = f"{class_name}: {conf:.2f}"
            
            # 获取文本尺寸 - 使用更大的字体
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, self.font_thickness
            )
            
            # 计算标签背景区域
            label_height = text_height + baseline + self.text_padding * 2
            label_width = text_width + self.text_padding * 2
            
            # 确保标签不会超出图像边界
            label_y1 = max(0, y1 - label_height)
            label_y2 = label_y1 + label_height
            label_x1 = x1
            label_x2 = min(image.shape[1], x1 + label_width)
            
            # 绘制标签背景 - 半透明效果
            overlay = image.copy()
            cv2.rectangle(overlay, (label_x1, label_y1), (label_x2, label_y2), color, -1)
            
            # 混合原图和覆盖层以创建半透明效果
            alpha = 0.8  # 透明度
            cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
            
            # 绘制标签边框
            cv2.rectangle(image, (label_x1, label_y1), (label_x2, label_y2), color, 2)
            
            # 绘制标签文本 - 使用白色文字增强对比度
            text_x = label_x1 + self.text_padding
            text_y = label_y1 + text_height + self.text_padding
            
            # 先绘制黑色阴影增强可读性
            cv2.putText(
                image, 
                label, 
                (text_x + 1, text_y + 1), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                self.font_scale, 
                (0, 0, 0),  # 黑色阴影
                self.font_thickness + 1
            )
            
            # 再绘制白色文字
            cv2.putText(
                image, 
                label, 
                (text_x, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                self.font_scale, 
                (255, 255, 255),  # 白色文字
                self.font_thickness
            )
    
    def _draw_keypoints(self, image, keypoints, boxes):
        """绘制关键点，过滤SM类别"""
        if boxes is None:
            return
            
        for i, (keypoint_set, box) in enumerate(zip(keypoints.xy, boxes)):
            cls = int(box.cls[0])
            
            # 过滤SM类别的关键点
            if cls in self.filtered_keypoint_classes:
                continue
            
            # 绘制关键点
            for kpt in keypoint_set:
                if len(kpt) >= 2:  # 确保有x, y坐标
                    x, y = int(kpt[0]), int(kpt[1])
                    
                    # 检查关键点是否在图片范围内
                    if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                        # 绘制外圈白色边框 - 更大更明显
                        cv2.circle(image, (x, y), self.keypoint_radius + 3, (255, 255, 255), 3)
                        # 绘制中圈黑色边框增强对比
                        cv2.circle(image, (x, y), self.keypoint_radius + 1, (0, 0, 0), 2)
                        # 绘制关键点核心 (红色圆圈)
                        cv2.circle(image, (x, y), self.keypoint_radius, self.keypoint_color, -1)
    
    def predict_folder(self, folder_path, **kwargs):
        """
        对文件夹中的所有图片进行预测
        Args:
            folder_path: 图片文件夹路径
            **kwargs: 传递给predict_image的其他参数
        """
        folder_path = Path(folder_path)
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        image_files = [
            f for f in folder_path.iterdir() 
            if f.suffix.lower() in image_extensions
        ]
        
        if not image_files:
            print(f"在 {folder_path} 中未找到图片文件")
            return
        
        print(f"找到 {len(image_files)} 张图片，开始预测...")
        
        for i, image_file in enumerate(image_files, 1):
            print(f"处理第 {i}/{len(image_files)} 张图片: {image_file.name}")
            self.predict_image(image_file, **kwargs)
    
    def set_parameters(self, keypoint_color=None, keypoint_radius=None, 
                      filtered_classes=None, class_colors=None,
                      font_scale=None, font_thickness=None, text_padding=None):
        """
        调整预测参数
        Args:
            keypoint_color: 关键点颜色 (BGR格式)
            keypoint_radius: 关键点半径
            filtered_classes: 要过滤关键点的类别列表
            class_colors: 自定义类别颜色字典
            font_scale: 字体大小比例
            font_thickness: 字体粗细
            text_padding: 文字边距
        """
        if keypoint_color is not None:
            self.keypoint_color = keypoint_color
        if keypoint_radius is not None:
            self.keypoint_radius = keypoint_radius
        if filtered_classes is not None:
            self.filtered_keypoint_classes = filtered_classes
        if class_colors is not None:
            self.class_colors.update(class_colors)
        if font_scale is not None:
            self.font_scale = font_scale
        if font_thickness is not None:
            self.font_thickness = font_thickness
        if text_padding is not None:
            self.text_padding = text_padding

def main():
    parser = argparse.ArgumentParser(description='YOLO模型预测脚本')
    parser.add_argument('--model', type=str, required=True, help='模型文件路径 (.pt)')
    parser.add_argument('--source', type=str, required=True, help='输入图片或文件夹路径')
    parser.add_argument('--output', type=str, default='predictions', help='输出目录')
    parser.add_argument('--conf', type=float, default=0.25, help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.45, help='NMS的IoU阈值')
    parser.add_argument('--keypoint-radius', type=int, default=3, help='关键点半径')
    parser.add_argument('--font-scale', type=float, default=1.0, help='字体大小比例')
    parser.add_argument('--font-thickness', type=int, default=2, help='字体粗细')
    
    args = parser.parse_args()
    
    # 创建预测器
    predictor = YOLOPredictor(args.model)
    
    # 调整参数
    predictor.set_parameters(
        keypoint_radius=args.keypoint_radius,
        font_scale=args.font_scale,
        font_thickness=args.font_thickness
    )
    
    # 预测
    source_path = Path(args.source)
    if source_path.is_file():
        # 单张图片预测
        predictor.predict_image(
            source_path, 
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            output_dir=args.output
        )
    elif source_path.is_dir():
        # 文件夹预测
        predictor.predict_folder(
            source_path,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            output_dir=args.output
        )
    else:
        print(f"路径不存在: {args.source}")

if __name__ == "__main__":
    # 示例用法
    if len(os.sys.argv) == 1:
        # 直接运行的示例
        model_path = r"/home/hipeson/cxl/ultralytics-yolo11-main/runs/train/yolo11s-pose_SOEP_AIFI_C2PSA-DYT/exp_seg9/weights/best.pt"  # 替换为您的模型路径
        image_path = r"/home/hipeson/cxl/ultralytics-yolo11-main/dataset9/train/images/00311.jpg"  # 替换为您的测试图片路径
        
        # 创建预测器
        predictor = YOLOPredictor(model_path)
        
        # 可以调整参数 - 现在包含文字显示参数
        predictor.set_parameters(
            keypoint_radius=8,     # 增大关键点大小 (建议6-10)
            font_scale=1.2,        # 增大字体 (默认1.0，可以设置到1.5甚至2.0)
            font_thickness=3,      # 增加字体粗细
            text_padding=10        # 增加文字边距
            # 如果需要过滤其他类别的关键点，修改这里
            # filtered_classes=[0, 1]  # 过滤SM和Am类别的关键点
        )
        
        # 进行预测
        predictor.predict_image(
            image_path,
            conf_threshold=0.3,   # 置信度阈值
            iou_threshold=0.5,    # NMS阈值
            save_result=True,
            output_dir="predictions"
        )
    else:
        main()