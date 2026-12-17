"""
vision/pose.py

MediaPipe Pose Landmarker 人体姿态检测器。

适配：
    MediaPipe 1.0.1

当前功能：
1. 接收 OpenCV BGR 图片
2. 使用 MediaPipe Pose Landmarker
3. 检测人体姿态
4. 获取人体 33 个关键点
5. 返回关键点坐标和可见度

设计原则：
- 不保存图片
- 不写入本地图片文件
- 不影响实时语音面试
- 使用轻量级 Lite 模型
- CPU 运行
"""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp


# ============================================================
# MediaPipe Pose 模型路径
# ============================================================

MODEL_PATH = Path(
    r"D:\HKI_Agent\vision\models\pose_landmarker_lite.task"
)


class PoseDetector:
    """
    MediaPipe Pose Landmarker 检测器。
    """

    def __init__(self):

        print(
            "[POSE] 初始化 MediaPipe Pose Landmarker"
        )

        # ====================================================
        # 检查模型文件
        # ====================================================

        print(
            f"[POSE] 模型路径: {MODEL_PATH}"
        )

        if not MODEL_PATH.exists():

            raise FileNotFoundError(
                f"找不到 MediaPipe Pose 模型文件: "
                f"{MODEL_PATH}"
            )

        # ====================================================
        # MediaPipe Tasks
        # ====================================================

        self.mp_tasks = mp.tasks

        self.BaseOptions = (
            mp.tasks.BaseOptions
        )

        self.PoseLandmarker = (
            mp.tasks.vision.PoseLandmarker
        )

        self.PoseLandmarkerOptions = (
            mp.tasks.vision.PoseLandmarkerOptions
        )

        self.VisionRunningMode = (
            mp.tasks.vision.RunningMode
        )

        # ====================================================
        # Pose Landmarker 配置
        # ====================================================

        options = (
            self.PoseLandmarkerOptions(

                # 模型
                base_options=self.BaseOptions(
                    model_asset_path=str(
                        MODEL_PATH
                    )
                ),

                # 视频模式
                running_mode=(
                    self.VisionRunningMode.VIDEO
                ),

                # 最少检测置信度
                min_pose_detection_confidence=0.5,

                # 最少姿态存在置信度
                min_pose_presence_confidence=0.5,

                # 最少跟踪置信度
                min_tracking_confidence=0.5,

                # 不输出分割掩码
                output_segmentation_masks=False,
            )
        )

        # ====================================================
        # 创建 Pose Landmarker
        # ====================================================

        self.landmarker = (
            self.PoseLandmarker.create_from_options(
                options
            )
        )

        # 视频时间戳
        self.timestamp_ms = 0

        print(
            "[POSE] MediaPipe Pose Landmarker 初始化成功"
        )

    # ========================================================
    # 人体姿态检测
    # ========================================================

    def detect(self, frame):
        """
        对一帧 OpenCV BGR 图片进行人体姿态检测。

        参数：
            frame:
                OpenCV BGR 图片

        返回：
            {
                "pose_detected": bool,
                "pose_count": int,
                "landmark_count": int,
                "landmarks": [...]
            }
        """

        if frame is None:

            raise ValueError(
                "输入 frame 为空"
            )

        # ====================================================
        # BGR → RGB
        # ====================================================

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # ====================================================
        # OpenCV → MediaPipe Image
        # ====================================================

        mp_image = mp.Image(
            image_format=(
                mp.ImageFormat.SRGB
            ),
            data=rgb_frame
        )

        # ====================================================
        # 更新时间戳
        # ====================================================

        self.timestamp_ms += 1

        # ====================================================
        # Pose 推理
        # ====================================================

        result = (
            self.landmarker.detect_for_video(
                mp_image,
                self.timestamp_ms
            )
        )

        # ====================================================
        # 没有检测到人体
        # ====================================================

        if not result.pose_landmarks:

            return {
                "pose_detected": False,
                "pose_count": 0,
                "landmark_count": 0,
                "landmarks": [],
            }

        # ====================================================
        # 获取人体姿态
        # ====================================================

        #
        # pose_landmarks 的结构：
        #
        # [
        #     第一个人 33 个关键点,
        #     第二个人 33 个关键点,
        #     ...
        # ]
        #

        pose_count = len(
            result.pose_landmarks
        )

        # ====================================================
        # 当前先处理第一个人
        # ====================================================

        first_pose = (
            result.pose_landmarks[0]
        )

        landmarks = []

        for index, landmark in enumerate(
            first_pose
        ):

            landmarks.append({

                # 关键点编号
                "id": index,

                # 归一化 X
                "x": round(
                    float(landmark.x),
                    4
                ),

                # 归一化 Y
                "y": round(
                    float(landmark.y),
                    4
                ),

                # 深度 Z
                "z": round(
                    float(landmark.z),
                    4
                ),

                # 可见度
                "visibility": round(
                    float(
                        landmark.visibility
                    ),
                    4
                ),
            })

        # ====================================================
        # 返回结果
        # ====================================================

        return {

            "pose_detected": True,

            "pose_count": pose_count,

            "landmark_count": len(
                landmarks
            ),

            "landmarks": landmarks,
        }

    # ========================================================
    # 释放资源
    # ========================================================

    def close(self):
        """
        释放 MediaPipe Pose Landmarker。
        """

        if self.landmarker is not None:

            self.landmarker.close()

        print(
            "[POSE] MediaPipe Pose Landmarker 已关闭"
        )