import cv2
import numpy as np
from ultralytics import YOLO
import os
from pathlib import Path
import argparse

class YOLOPredictor:
    def __init__(self, model_path, yaml_path=None):
        self.model = YOLO(model_path)

        # 类别名称
        self.class_names = {
            0: "SMB",  # 丹参苗
            1: "Am",
            2: "Por",
            3: "Co",
            4: "Poa",
            5: "Eu"
        }

        # 类别颜色
        self.class_colors = {
            0: (255, 0, 0),      # SM - 蓝色
            1: (0, 255, 0),      # Am - 绿色
            2: (0, 0, 255),      # Por - 红色
            3: (255, 255, 0),    # Co - 青色
            4: (255, 0, 255),    # Poa - 品红色
            5: (0, 255, 255),    # Eu - 黄色
        }

        self.keypoint_color = (0, 0, 255)
        self.keypoint_radius = 6
        self.filtered_keypoint_classes = [0]
        self.font_scale = 1.0
        self.font_thickness = 2
        self.text_padding = 8

    def predict_image(self, image_path, conf_threshold=0.25, iou_threshold=0.45,
                      save_result=True, output_dir="predictions"):

        image = cv2.imread(str(image_path))
        if image is None:
            print(f"无法读取图片: {image_path}")
            return None

        original_image = image.copy()

        results = self.model.predict(
            source=image,
            conf=conf_threshold,
            iou=iou_threshold,
            save=False,
            verbose=False
        )

        if len(results) > 0:
            result = results[0]

            if result.boxes is not None:
                self._draw_boxes(image, result.boxes)

            if hasattr(result, 'keypoints') and result.keypoints is not None:
                self._process_keypoints_and_strategy(image, result.keypoints, result.boxes)

        if save_result:
            os.makedirs(output_dir, exist_ok=True)
            filename = Path(image_path).stem + "_predicted.jpg"
            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, image)
            print(f"预测结果已保存: {output_path}")

            comparison_path = os.path.join(output_dir, Path(image_path).stem + "_comparison.jpg")
            comparison = np.hstack([original_image, image])
            cv2.imwrite(comparison_path, comparison)
            print(f"对比图已保存: {comparison_path}")

        return image, results

    def _draw_boxes(self, image, boxes):
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            class_name = self.class_names.get(cls, f"Class_{cls}")
            color = self.class_colors.get(cls, (255, 255, 255))

            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)

            label = f"{class_name}: {conf:.2f}"
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, self.font_thickness
            )

            label_height = text_height + baseline + self.text_padding * 2
            label_width = text_width + self.text_padding * 2

            label_y1 = max(0, y1 - label_height)
            label_y2 = label_y1 + label_height
            label_x1 = x1
            label_x2 = min(image.shape[1], x1 + label_width)

            overlay = image.copy()
            cv2.rectangle(overlay, (label_x1, label_y1), (label_x2, label_y2), color, -1)
            alpha = 0.8
            cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
            cv2.rectangle(image, (label_x1, label_y1), (label_x2, label_y2), color, 2)

            text_x = label_x1 + self.text_padding
            text_y = label_y1 + text_height + self.text_padding

            cv2.putText(
                image,
                label,
                (text_x + 1, text_y + 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                (0, 0, 0),
                self.font_thickness + 1
            )
            cv2.putText(
                image,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                (255, 255, 255),
                self.font_thickness
            )

    def _process_keypoints_and_strategy(self, image, keypoints, boxes):
        if boxes is None:
            return

        for i, (keypoint_set, box) in enumerate(zip(keypoints.xy, boxes)):
            cls = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if cls in self.filtered_keypoint_classes:
                continue

            if len(keypoint_set) < 1 or len(keypoint_set[0]) < 2:
                continue

            cx, cy = int(keypoint_set[0][0]), int(keypoint_set[0][1])

            # 圆形扫描：Am、Poa、Eu
            if cls in [1, 4, 5]:
                cv2.circle(image, (cx, cy), 15, self.class_colors.get(cls, (255, 255, 255)), 2)

            # 圆形 + 对角线扫描：Por、Co
            elif cls in [2, 3]:
                cv2.circle(image, (cx, cy), 15, self.class_colors.get(cls, (255, 255, 255)), 2)

                diag_distance = int(np.hypot(x2 - x1, y2 - y1))
                num_points = max(3, diag_distance // 40)
                for t in np.linspace(0, 1, num_points):
                    dx = int(x1 + t * (x2 - x1))
                    dy = int(y1 + t * (y2 - y1))
                    cv2.circle(image, (dx, dy), 10, self.class_colors.get(cls, (200, 200, 200)), 2)

    def predict_folder(self, folder_path, **kwargs):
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

    predictor = YOLOPredictor(args.model)
    predictor.set_parameters(
        keypoint_radius=args.keypoint_radius,
        font_scale=args.font_scale,
        font_thickness=args.font_thickness
    )

    source_path = Path(args.source)
    if source_path.is_file():
        predictor.predict_image(
            source_path,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            output_dir=args.output
        )
    elif source_path.is_dir():
        predictor.predict_folder(
            source_path,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            output_dir=args.output
        )
    else:
        print(f"路径不存在: {args.source}")

if __name__ == "__main__":
    if len(os.sys.argv) == 1:
        model_path = r"C:\Users\CXL01\Desktop\ultralytics-yolo11-main-0415\weights\best.pt"
        image_path = r"C:\Users\CXL01\Desktop\ultralytics-yolo11-main-0415\ultralytics-yolo11-main\data1(xhhz)\test\images\IMG_20240816_170157.jpg"

        predictor = YOLOPredictor(model_path)
        predictor.set_parameters(
            keypoint_radius=8,
            font_scale=1.2,
            font_thickness=3,
            text_padding=10
        )

        predictor.predict_image(
            image_path,
            conf_threshold=0.3,
            iou_threshold=0.5,
            save_result=True,
            output_dir="predictions"
        )
    else:
        main()
