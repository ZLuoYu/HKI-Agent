from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np


# ============================================================
# 配置
# ============================================================

MODEL_PATH = Path(
    r"D:\HKI_Agent\vision\models\face_landmarker.task"
)


class FaceDetector:
    """
    MediaPipe Face Landmarker 人脸检测器

    功能：
    1. 检测人脸
    2. 获取人脸关键点
    3. 根据关键点估算头部朝向
       - forward：正面
       - left：向左
       - right：向右
       - down：低头
       - up：抬头
       - unknown：无法判断

    注意：
    - 不做人脸识别
    - 不保存图片
    - 不记录人脸身份
    """

    def __init__(self):
        print("[FACE] 初始化 MediaPipe Face Landmarker")

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"[FACE] 找不到模型文件: {MODEL_PATH}"
            )

        print(f"[FACE] 模型路径: {MODEL_PATH}")

        # ----------------------------------------------------
        # MediaPipe Tasks API
        # ----------------------------------------------------

        self.BaseOptions = mp.tasks.BaseOptions
        self.FaceLandmarker = mp.tasks.vision.FaceLandmarker
        self.FaceLandmarkerOptions = (
            mp.tasks.vision.FaceLandmarkerOptions
        )
        self.RunningMode = mp.tasks.vision.RunningMode

        options = self.FaceLandmarkerOptions(
            base_options=self.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),

            # 使用 VIDEO 模式，适合连续摄像头帧
            running_mode=self.RunningMode.VIDEO,

            # 面试场景目前只关心主要面试者
            num_faces=1,

            # 检测置信度
            min_face_detection_confidence=0.5,

            # 人脸存在置信度
            min_face_presence_confidence=0.5,

            # 跟踪置信度
            min_tracking_confidence=0.5,

            # 第一版暂时不需要表情 blendshape
            output_face_blendshapes=False,

            # 第一版主要通过 landmark 自己计算头部方向
            output_facial_transformation_matrixes=False,
        )

        try:
            self.landmarker = self.FaceLandmarker.create_from_options(
                options
            )
        except Exception as e:
            print(f"[FACE] Face Landmarker 初始化失败: {e}")
            raise

        # MediaPipe VIDEO 模式要求 timestamp 单调递增
        self.timestamp_ms = 0

        print("[FACE] MediaPipe Face Landmarker 初始化成功")

    # ========================================================
    # 时间戳
    # ========================================================

    def _next_timestamp(self) -> int:
        """
        生成单调递增的毫秒时间戳。
        """

        now = int(time.monotonic() * 1000)

        if now <= self.timestamp_ms:
            self.timestamp_ms += 1
        else:
            self.timestamp_ms = now

        return self.timestamp_ms

    # ========================================================
    # landmark 辅助函数
    # ========================================================

    @staticmethod
    def _point(
        landmarks: list[Any],
        index: int,
    ) -> np.ndarray | None:
        """
        获取某一个 landmark 的 xyz 坐标。
        """

        if landmarks is None:
            return None

        if index < 0 or index >= len(landmarks):
            return None

        p = landmarks[index]

        return np.array(
            [
                float(p.x),
                float(p.y),
                float(getattr(p, "z", 0.0)),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _distance(
        a: np.ndarray | None,
        b: np.ndarray | None,
    ) -> float:
        if a is None or b is None:
            return 0.0

        return float(np.linalg.norm(a - b))

    # ========================================================
    # 计算头部朝向
    # ========================================================

    def _estimate_head_direction(
        self,
        landmarks: list[Any],
    ) -> dict[str, Any]:
        """
        根据人脸关键点估算头部方向。

        这里不追求医学/三维姿态级别的精确角度，
        面试监控第一版主要判断：

            forward
            left
            right
            down
            up
            unknown

        使用的关键点：

        1   鼻尖
        33  左眼外侧附近
        263 右眼外侧附近
        61  左嘴角
        291 右嘴角
        152 下巴
        10  额头附近
        """

        # MediaPipe Face Mesh / Face Landmarker 常用关键点
        NOSE = 1
        LEFT_EYE = 33
        RIGHT_EYE = 263
        LEFT_MOUTH = 61
        RIGHT_MOUTH = 291
        CHIN = 152
        FOREHEAD = 10

        nose = self._point(landmarks, NOSE)
        left_eye = self._point(landmarks, LEFT_EYE)
        right_eye = self._point(landmarks, RIGHT_EYE)

        left_mouth = self._point(landmarks, LEFT_MOUTH)
        right_mouth = self._point(landmarks, RIGHT_MOUTH)

        chin = self._point(landmarks, CHIN)
        forehead = self._point(landmarks, FOREHEAD)

        if (
            nose is None
            or left_eye is None
            or right_eye is None
            or chin is None
            or forehead is None
        ):
            return {
                "head_direction": "unknown",
                "head_yaw": 0.0,
                "head_pitch": 0.0,
                "head_confidence": 0.0,
            }

        # ----------------------------------------------------
        # 1. 左右方向
        # ----------------------------------------------------

        eye_center = (left_eye + right_eye) / 2.0

        eye_width = self._distance(
            left_eye,
            right_eye,
        )

        if eye_width < 1e-6:
            return {
                "head_direction": "unknown",
                "head_yaw": 0.0,
                "head_pitch": 0.0,
                "head_confidence": 0.0,
            }

        # 鼻子相对于两眼中心的水平偏移
        horizontal_offset = (
            nose[0] - eye_center[0]
        ) / eye_width

        # ----------------------------------------------------
        # 2. 上下方向
        # ----------------------------------------------------

        face_height = self._distance(
            forehead,
            chin,
        )

        if face_height < 1e-6:
            return {
                "head_direction": "unknown",
                "head_yaw": 0.0,
                "head_pitch": 0.0,
                "head_confidence": 0.0,
            }

        # 鼻子在额头→下巴之间的位置
        vertical_ratio = (
            nose[1] - forehead[1]
        ) / face_height

        # ----------------------------------------------------
        # 3. 嘴巴辅助左右判断
        # ----------------------------------------------------

        mouth_offset = 0.0

        if left_mouth is not None and right_mouth is not None:
            mouth_center = (
                left_mouth + right_mouth
            ) / 2.0

            mouth_offset = (
                nose[0] - mouth_center[0]
            ) / eye_width

        # 综合鼻子和嘴巴
        horizontal_score = (
            horizontal_offset * 0.75
            + mouth_offset * 0.25
        )

        # ----------------------------------------------------
        # 4. 粗略估算角度
        #
        # 这里不是严格 3D head pose。
        # 主要用于后续“持续偏头/低头”的规则判断。
        # ----------------------------------------------------

        head_yaw = horizontal_score * 70.0

        # MediaPipe 图像坐标：
        # y 越大越靠下
        #
        # 因此 vertical_ratio 越大，
        # 通常意味着脸部整体向下。
        head_pitch = (
            (vertical_ratio - 0.50) * 80.0
        )

        # ----------------------------------------------------
        # 5. 分类
        # ----------------------------------------------------

        direction = "forward"

        # 低头优先级最高
        if head_pitch > 14:
            direction = "down"

        # 抬头
        elif head_pitch < -14:
            direction = "up"

        # 左右
        elif horizontal_score > 0.18:
            direction = "right"

        elif horizontal_score < -0.18:
            direction = "left"

        else:
            direction = "forward"

        # ----------------------------------------------------
        # 6. 简单置信度
        # ----------------------------------------------------

        confidence = 1.0

        # 如果脸部很小，降低置信度
        if eye_width < 0.04:
            confidence *= 0.5

        # 偏转过大时，关键点可能变得不稳定
        if abs(horizontal_score) > 0.45:
            confidence *= 0.7

        confidence = max(
            0.0,
            min(1.0, confidence),
        )

        return {
            "head_direction": direction,
            "head_yaw": round(float(head_yaw), 2),
            "head_pitch": round(float(head_pitch), 2),
            "head_confidence": round(
                float(confidence),
                3,
            ),
        }

    # ========================================================
    # 单帧处理
    # ========================================================

    def process_frame(
        self,
        frame: np.ndarray,
    ) -> dict[str, Any]:
        """
        输入 OpenCV BGR 图像。

        返回：

        {
            "success": True,
            "face_detected": True,
            "face_count": 1,
            "face_landmark_count": 478,
            "head_direction": "forward",
            "head_yaw": ...,
            "head_pitch": ...,
            "head_confidence": ...
        }
        """

        if frame is None:
            return {
                "success": False,
                "face_detected": False,
                "face_count": 0,
                "face_landmark_count": 0,
                "head_direction": "unknown",
                "head_yaw": 0.0,
                "head_pitch": 0.0,
                "head_confidence": 0.0,
                "message": "输入图像为空",
            }

        if not isinstance(frame, np.ndarray):
            return {
                "success": False,
                "face_detected": False,
                "face_count": 0,
                "face_landmark_count": 0,
                "head_direction": "unknown",
                "head_yaw": 0.0,
                "head_pitch": 0.0,
                "head_confidence": 0.0,
                "message": "输入图像格式错误",
            }

        # ----------------------------------------------------
        # BGR → RGB
        # ----------------------------------------------------

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        # ----------------------------------------------------
        # 创建 MediaPipe Image
        # ----------------------------------------------------

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        # ----------------------------------------------------
        # 执行检测
        # ----------------------------------------------------

        timestamp_ms = self._next_timestamp()

        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp_ms,
        )

        # ----------------------------------------------------
        # 没有人脸
        # ----------------------------------------------------

        if not result.face_landmarks:
            return {
                "success": True,
                "face_detected": False,
                "face_count": 0,
                "face_landmark_count": 0,
                "head_direction": "unknown",
                "head_yaw": 0.0,
                "head_pitch": 0.0,
                "head_confidence": 0.0,
            }

        # ----------------------------------------------------
        # 第一张脸
        # ----------------------------------------------------

        face_landmarks = result.face_landmarks[0]

        pose_result = self._estimate_head_direction(
            face_landmarks
        )

        return {
            "success": True,
            "face_detected": True,
            "face_count": len(result.face_landmarks),

            # 注意：
            # 这里不是“检测到这么多个人脸特征”，
            # 而是模型返回的 landmark 数量。
            "face_landmark_count": len(face_landmarks),

            **pose_result,
        }

    # ========================================================
    # JPEG 处理
    # ========================================================

    def process_jpeg(
        self,
        image_bytes: bytes,
    ) -> dict[str, Any]:
        """
        输入 JPEG bytes。

        方便直接接你现在的 WebSocket 摄像头数据。
        """

        if not image_bytes:
            return {
                "success": False,
                "face_detected": False,
                "face_count": 0,
                "face_landmark_count": 0,
                "head_direction": "unknown",
                "head_yaw": 0.0,
                "head_pitch": 0.0,
                "head_confidence": 0.0,
                "message": "JPEG 数据为空",
            }

        try:
            image_array = np.frombuffer(
                image_bytes,
                dtype=np.uint8,
            )

            frame = cv2.imdecode(
                image_array,
                cv2.IMREAD_COLOR,
            )

            if frame is None:
                return {
                    "success": False,
                    "face_detected": False,
                    "face_count": 0,
                    "face_landmark_count": 0,
                    "head_direction": "unknown",
                    "head_yaw": 0.0,
                    "head_pitch": 0.0,
                    "head_confidence": 0.0,
                    "message": "JPEG 解码失败",
                }

            return self.process_frame(frame)

        except Exception as e:
            print(f"[FACE] JPEG 处理失败: {e}")

            return {
                "success": False,
                "face_detected": False,
                "face_count": 0,
                "face_landmark_count": 0,
                "head_direction": "unknown",
                "head_yaw": 0.0,
                "head_pitch": 0.0,
                "head_confidence": 0.0,
                "message": str(e),
            }

    # ========================================================
    # 关闭
    # ========================================================

    def close(self):
        """
        释放 MediaPipe Face Landmarker。
        """

        try:
            if hasattr(self, "landmarker"):
                self.landmarker.close()

            print("[FACE] Face Landmarker 已关闭")

        except Exception as e:
            print(f"[FACE] 关闭 Face Landmarker 时出现异常: {e}")


# ============================================================
# 独立实例
#
# 注意：
# 这里暂时不要像 vision_worker 那样全局初始化。
# 先由测试代码手动创建，避免导入项目时就加载模型。
# ============================================================


if __name__ == "__main__":
    print("=" * 60)
    print("Face Landmarker 独立测试")
    print("=" * 60)

    detector = None

    try:
        detector = FaceDetector()

        # ----------------------------------------------------
        # 打开摄像头
        # ----------------------------------------------------

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            raise RuntimeError(
                "无法打开摄像头，请检查摄像头是否被其他程序占用。"
            )

        print("[FACE TEST] 摄像头已打开")
        print("[FACE TEST] 按 Q 退出")
        print()

        while True:
            ret, frame = cap.read()

            if not ret:
                print("[FACE TEST] 摄像头读取失败")
                break

            result = detector.process_frame(frame)

            # ------------------------------------------------
            # 显示结果
            # ------------------------------------------------

            if result["face_detected"]:

                direction = result["head_direction"]

                if direction == "forward":
                    text = "正面"
                elif direction == "left":
                    text = "向左"
                elif direction == "right":
                    text = "向右"
                elif direction == "down":
                    text = "低头"
                elif direction == "up":
                    text = "抬头"
                else:
                    text = "未知"

                display_text = (
                    f"Face: YES | "
                    f"Direction: {text} | "
                    f"Yaw: {result['head_yaw']:.1f} | "
                    f"Pitch: {result['head_pitch']:.1f}"
                )

            else:

                display_text = (
                    "Face: NO | "
                    "未检测到人脸"
                )

            # OpenCV 默认字体
            cv2.putText(
                frame,
                display_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(
                "Face Landmarker Test",
                frame,
            )

            # ------------------------------------------------
            # 控制台输出
            # ------------------------------------------------

            print(
                f"\r"
                f"face={result['face_detected']} | "
                f"count={result['face_count']} | "
                f"direction={result['head_direction']} | "
                f"yaw={result['head_yaw']:6.1f} | "
                f"pitch={result['head_pitch']:6.1f}"
                f"       ",
                end="",
                flush=True,
            )

            # Q 退出
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[FACE TEST] 用户终止测试")

    except Exception as e:
        print(f"\n[FACE TEST] 测试失败: {e}")

    finally:

        if detector is not None:
            detector.close()

        if "cap" in locals():
            cap.release()

        cv2.destroyAllWindows()

        print("\n[FACE TEST] 测试结束")