"""
vision/detector.py

YOLO + MediaPipe Pose + MediaPipe Face 视觉检测器。

当前功能：

1. 接收 JPEG 图片
2. JPEG 解码
3. YOLOv8n 检测人员
4. YOLOv8n 检测手机
5. 统计人员数量
6. 如果检测到人员，运行 MediaPipe Pose
7. 如果检测到人员，运行 MediaPipe Face Landmarker
8. 根据人脸关键点估算头部方向
9. 返回 YOLO + Pose + Face 检测结果

设计原则：

- 不保存图片
- 不写入本地图片文件
- 不修改实时语音面试
- YOLO 使用 CPU
- MediaPipe Pose 使用 CPU
- MediaPipe Face 使用 CPU
- YOLO 使用轻量级 yolov8n
- Pose 使用轻量级模型
- Face 使用 Face Landmarker
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from .pose import PoseDetector
from .face import FaceDetector


# ============================================================
# YOLO 模型路径
# ============================================================

MODEL_PATH = Path(
    r"D:\Yolov8\ultralytics-8.0.98\yolov8n.pt"
)


# ============================================================
# COCO 数据集类别
# ============================================================

# 0 = person
PERSON_CLASS_ID = 0

# 67 = cell phone
CELL_PHONE_CLASS_ID = 67


# ============================================================
# VisionDetector
# ============================================================

class VisionDetector:
    """
    YOLOv8n + MediaPipe Pose + MediaPipe Face。

    当前处理流程：

        摄像头 JPEG
              ↓
        OpenCV 解码
              ↓
        YOLOv8n
          ├── person
          └── cell phone
              ↓
        人员数量 / 手机状态
              ↓
        MediaPipe Pose
              ↓
        MediaPipe Face
              ↓
        头部方向
              ↓
        返回视觉结果
    """

    def __init__(self):

        print(
            "[VISION] 初始化 VisionDetector"
        )

        # ====================================================
        # 检查 YOLO 模型
        # ====================================================

        print(
            f"[VISION] YOLO 模型路径: {MODEL_PATH}"
        )

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"找不到 YOLO 模型文件: {MODEL_PATH}"
            )

        # ====================================================
        # 加载 YOLOv8n
        # ====================================================

        print(
            "[VISION] 正在加载 YOLOv8n..."
        )

        self.model = YOLO(
            str(MODEL_PATH)
        )

        print(
            "[VISION] YOLOv8n 加载成功"
        )

        # ====================================================
        # 推理设备
        # ====================================================

        self.device = "cpu"

        print(
            f"[VISION] 推理设备: {self.device}"
        )

        # ====================================================
        # 初始化 MediaPipe Pose
        # ====================================================

        self.pose_detector = PoseDetector()

        print(
            "[VISION] Pose 检测器加载成功"
        )

        # ====================================================
        # 初始化 MediaPipe Face
        # ====================================================

        self.face_detector = FaceDetector()

        print(
            "[VISION] Face 检测器加载成功"
        )

        print(
            "[VISION] VisionDetector 初始化完成"
        )

    # ========================================================
    # JPEG 解码
    # ========================================================

    def decode_jpeg(
        self,
        image_bytes: bytes
    ):
        """
        JPEG bytes
        ↓
        OpenCV BGR frame

        不保存图片。
        """

        if not image_bytes:
            raise ValueError(
                "收到的图像数据为空"
            )

        np_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            np_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            raise ValueError(
                "JPEG 图像解码失败"
            )

        return frame

    # ========================================================
    # YOLO 检测
    # ========================================================

    def detect_yolo(
        self,
        frame
    ):
        """
        YOLOv8n 同时检测：

        0  = person
        67 = cell phone

        返回：

        {
            "person_detected": True,
            "person_count": 1,
            "phone_detected": False,
            "phone_count": 0
        }
        """

        if frame is None:
            raise ValueError(
                "输入 frame 为空"
            )

        # ----------------------------------------------------
        # YOLO 推理
        # ----------------------------------------------------

        results = self.model.predict(
            source=frame,

            device=self.device,

            # 同时检测 person + cell phone
            classes=[
                PERSON_CLASS_ID,
                CELL_PHONE_CLASS_ID
            ],

            conf=0.40,

            # 轻量化
            imgsz=416,

            verbose=False
        )

        # ----------------------------------------------------
        # 默认结果
        # ----------------------------------------------------

        person_count = 0
        phone_count = 0

        # ----------------------------------------------------
        # 解析结果
        # ----------------------------------------------------

        if results:

            result = results[0]

            if result.boxes is not None:

                boxes = result.boxes

                # 获取类别
                classes = boxes.cls

                if classes is not None:

                    class_ids = (
                        classes.cpu()
                        .numpy()
                        .astype(int)
                    )

                    for class_id in class_ids:

                        if class_id == PERSON_CLASS_ID:
                            person_count += 1

                        elif class_id == CELL_PHONE_CLASS_ID:
                            phone_count += 1

        # ----------------------------------------------------
        # 状态
        # ----------------------------------------------------

        person_detected = (
            person_count > 0
        )

        phone_detected = (
            phone_count > 0
        )

        return {
            "person_detected": person_detected,
            "person_count": person_count,

            "phone_detected": phone_detected,
            "phone_count": phone_count,
        }

    # ========================================================
    # 综合检测
    # ========================================================

    def detect(
        self,
        frame
    ):
        """
        综合：

        YOLO
        +
        Pose
        +
        Face
        """

        if frame is None:
            raise ValueError(
                "输入 frame 为空"
            )

        # ----------------------------------------------------
        # 图片尺寸
        # ----------------------------------------------------

        frame_height, frame_width = (
            frame.shape[:2]
        )

        # ====================================================
        # 1. YOLO
        # ====================================================

        yolo_result = (
            self.detect_yolo(
                frame
            )
        )

        person_detected = (
            yolo_result["person_detected"]
        )

        # ====================================================
        # 2. 默认 Pose
        # ====================================================

        pose_result = {
            "pose_detected": False,
            "landmark_count": 0,
            "landmarks": [],
        }

        # ====================================================
        # 3. 默认 Face
        # ====================================================

        face_result = {
            "face_detected": False,
            "face_count": 0,
            "face_landmark_count": 0,
            "head_direction": "unknown",
            "head_yaw": 0.0,
            "head_pitch": 0.0,
            "head_confidence": 0.0,
        }

        # ====================================================
        # 4. 检测人体
        # ====================================================

        if person_detected:

            # ------------------------------------------------
            # Pose
            # ------------------------------------------------

            pose_result = (
                self.pose_detector.detect(
                    frame
                )
            )

            # ------------------------------------------------
            # Face
            # ------------------------------------------------

            face_result = (
                self.face_detector.process_frame(
                    frame
                )
            )

        # ====================================================
        # 5. 返回结果
        # ====================================================

        return {

            # ------------------------------------------------
            # 基础状态
            # ------------------------------------------------

            "success": True,

            # ------------------------------------------------
            # 图片尺寸
            # ------------------------------------------------

            "frame_width": frame_width,
            "frame_height": frame_height,

            # ------------------------------------------------
            # YOLO
            # ------------------------------------------------

            **yolo_result,

            # ------------------------------------------------
            # MediaPipe Pose
            # ------------------------------------------------

            **pose_result,

            # ------------------------------------------------
            # MediaPipe Face
            # ------------------------------------------------

            **face_result,
        }

    # ========================================================
    # JPEG → YOLO + Pose + Face
    # ========================================================

    def process_jpeg(
        self,
        image_bytes: bytes
    ):
        """
        完整视觉处理流程：

        JPEG
          ↓
        OpenCV decode
          ↓
        YOLO
          ├── person
          └── cell phone
          ↓
        MediaPipe Pose
          ↓
        MediaPipe Face
          ↓
        Head Direction
        """

        # ----------------------------------------------------
        # JPEG → OpenCV
        # ----------------------------------------------------

        frame = self.decode_jpeg(
            image_bytes
        )

        # ----------------------------------------------------
        # YOLO + Pose + Face
        # ----------------------------------------------------

        result = self.detect(
            frame
        )

        return result

    # ========================================================
    # 关闭
    # ========================================================

    def close(self):
        """
        释放视觉检测器资源。
        """

        # ----------------------------------------------------
        # Pose
        # ----------------------------------------------------

        if self.pose_detector is not None:

            self.pose_detector.close()

        # ----------------------------------------------------
        # Face
        # ----------------------------------------------------

        if self.face_detector is not None:

            self.face_detector.close()

        print(
            "[VISION] VisionDetector 已关闭"
        )