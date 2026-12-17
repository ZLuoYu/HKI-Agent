
"""
vision/vision_worker.py

视觉检测 Worker。

作用：

浏览器发送 JPEG
        ↓
Vision Worker
        ↓
VisionDetector
        ├── YOLO
        ├── Pose
        └── Face
        ↓
ClothingDetector
        ↓
BehaviorAnalyzer
        ↓
AppearanceAnalyzer
        ↓
返回视觉 + 行为 + 职业形象检测结果


注意：

视觉检测不能阻塞实时语音面试。

因此 OpenCV / YOLO / MediaPipe 等 CPU 工作
全部放到线程池中执行。


当前设计：

浏览器
    ↓
JPEG
    ↓
VisionWorker
    ↓
VisionDetector
    ├── YOLO
    ├── Pose
    └── Face
    ↓
ClothingDetector
    ├── 衬衫
    ├── 长裤
    ├── 短裤
    ├── 裙子
    ├── 连衣裙
    ├── 外套
    ├── 帽子
    ├── 太阳镜
    ├── 包
    └── 鞋
    ↓
BehaviorAnalyzer
    ↓
AppearanceAnalyzer
    ↓
最终视觉状态
"""


from __future__ import annotations


# =========================================================
# 标准库
# =========================================================

import asyncio

from concurrent.futures import ThreadPoolExecutor


# =========================================================
# 第三方库
# =========================================================

import cv2
import numpy as np


# =========================================================
# 项目内部模块
# =========================================================

from .detector import VisionDetector
from .behavior import BehaviorAnalyzer
from .clothing import ClothingDetector
from .appearance import AppearanceAnalyzer


class VisionWorker:
    """
    视觉处理 Worker。

    当前只有一个视觉检测线程。

    这样做的原因：

    你的电脑性能比较有限，
    我们不希望同时跑多个视觉检测任务。

    Worker 的处理链：

        JPEG
          ↓
        VisionDetector
          ↓
        ClothingDetector
          ↓
        BehaviorAnalyzer
          ↓
        AppearanceAnalyzer
          ↓
        result
    """

    def __init__(self):

        # =================================================
        # 1. 原有 Vision Detector
        # =================================================
        #
        # 负责：
        #
        # YOLO
        #   ├── person
        #   └── phone
        #
        # MediaPipe Pose
        #
        # MediaPipe Face
        #
        # 这一部分保持原来的实现。
        #

        self.detector = VisionDetector()


        # =================================================
        # 2. 新增 Clothing Detector
        # =================================================
        #
        # 使用单独的 YOLOv8 服装模型。
        #
        # 负责识别具体衣物类型，例如：
        #
        # 衬衫
        # 长裤
        # 短裤
        # 裙子
        # 连衣裙
        # 外套
        # 帽子
        # 太阳镜
        # 包
        # 鞋
        #
        # ClothingDetector 内部会限制检测频率，
        # 不会每一帧都执行一次服装 YOLO。
        #
        # 这样可以降低轻薄本 CPU 占用。
        #

        self.clothing = ClothingDetector()


        # =================================================
        # 3. 原有 Behavior Analyzer
        # =================================================
        #
        # 负责：
        #
        # 看左
        # 看右
        # 低头
        # 抬头
        # 手机
        # 多人
        # 无人
        # 人脸丢失
        #
        # 原有逻辑保持不变。
        #

        self.behavior = BehaviorAnalyzer()


        # =================================================
        # 4. 新增 Appearance Analyzer
        # =================================================
        #
        # 负责整理服装检测结果。
        #
        # 当前阶段主要输出：
        #
        # appearance_state
        # appearance_label
        # appearance_level
        # appearance_clothing_types
        #
        # 暂时不进行复杂的职业形象评分。
        #

        self.appearance = AppearanceAnalyzer()


        # =================================================
        # 5. 单线程线程池
        # =================================================
        #
        # 非常重要：
        #
        # 这里继续保持 max_workers=1。
        #
        # 不额外创建多个视觉线程。
        #
        # 原因是你的电脑性能有限，
        # YOLO + MediaPipe 已经会占用一定 CPU。
        #
        # 服装 YOLO 再增加线程可能导致：
        #
        # CPU 占用过高
        # ↓
        # 面试语音卡顿
        # ↓
        # 浏览器画面卡顿
        #
        # 所以继续单线程。
        #

        self.executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="vision"
        )


        # =================================================
        # 初始化日志
        # =================================================

        print(
            "[VISION] VisionWorker 初始化成功"
        )

        print(
            "[VISION] "
            "VisionDetector + "
            "ClothingDetector + "
            "BehaviorAnalyzer + "
            "AppearanceAnalyzer 已加载"
        )


    # =====================================================
    # 同步视觉处理
    # =====================================================

    def _process_sync(
        self,
        image_bytes: bytes
    ):
        """
        在线程池中执行完整视觉处理流程。

        JPEG
          ↓
        VisionDetector
          ↓
        ClothingDetector
          ↓
        BehaviorAnalyzer
          ↓
        AppearanceAnalyzer
          ↓
        最终结果
        """


        # =================================================
        # 第一步：原有视觉检测
        # =================================================
        #
        # 这里继续使用原来的：
        #
        # VisionDetector.process_jpeg()
        #
        # 不修改你现有的：
        #
        # YOLO
        # Pose
        # Face
        #

        vision_result = self.detector.process_jpeg(
            image_bytes
        )


        # =================================================
        # 第二步：JPEG 解码
        # =================================================
        #
        # VisionDetector 内部已经会解码 JPEG，
        # 但是 ClothingDetector 需要 OpenCV frame。
        #
        # 因此这里单独进行一次 JPEG → BGR。
        #
        # 这只是 OpenCV 解码，不会重新执行 YOLO。
        #

        frame = None

        try:

            frame = cv2.imdecode(
                np.frombuffer(
                    image_bytes,
                    dtype=np.uint8
                ),
                cv2.IMREAD_COLOR
            )

        except Exception as e:

            print(
                f"[VISION] JPEG 解码异常: {e}"
            )


        # =================================================
        # 第三步：服装检测
        # =================================================
        #
        # ClothingDetector.process()
        #
        # 内部已经进行检测频率控制。
        #
        # 所以：
        #
        # VisionWorker
        #      ↓
        # 每一帧都调用 process()
        #
        # 但 ClothingDetector
        #      ↓
        # 不会每一帧都真正跑 YOLO。
        #
        # 例如设置 interval=1.5：
        #
        # 第1帧 → YOLO检测
        #
        # 后面的帧 → 使用缓存
        #
        # 1.5秒后 → 再检测一次
        #

        clothing_result = {}


        if frame is not None:

            try:

                clothing_result = (
                    self.clothing.process(
                        frame
                    )
                )

            except Exception as e:

                print(
                    "[VISION] "
                    f"ClothingDetector 异常: {e}"
                )

                clothing_result = {

                    "clothing_detected": False,

                    "clothing_count": 0,

                    "clothing_types": [],

                    "clothing_items": [],

                    "clothing_error": str(e),
                }

        else:

            clothing_result = {

                "clothing_detected": False,

                "clothing_count": 0,

                "clothing_types": [],

                "clothing_items": [],

                "clothing_error": "JPEG 解码失败",
            }


        # =================================================
        # 第四步：合并视觉 + 服装检测结果
        # =================================================
        #
        # 现在 combined_result 中同时拥有：
        #
        # 原视觉：
        #
        # yolo
        # pose
        # face
        #
        # 服装：
        #
        # clothing_detected
        # clothing_count
        # clothing_types
        # clothing_items
        #

        combined_result = {

            **vision_result,

            **clothing_result,

        }


        # =================================================
        # 第五步：行为分析
        # =================================================
        #
        # 这里继续使用你原来的
        # BehaviorAnalyzer。
        #
        # 不修改行为判断逻辑。
        #

        behavior_result = self.behavior.analyze(
            combined_result
        )


        # =================================================
        # 第六步：职业形象分析
        # =================================================
        #
        # AppearanceAnalyzer 根据：
        #
        # person_count
        #
        # clothing_types
        #
        # clothing_items
        #
        # 生成：
        #
        # appearance_state
        # appearance_label
        # appearance_level
        # appearance_clothing_types
        #

        appearance_result = (
            self.appearance.analyze(
                combined_result
            )
        )


        # =================================================
        # 第七步：最终统一结果
        # =================================================
        #
        # 最终返回给 FastAPI / WebSocket。
        #
        # 包含：
        #
        # -----------------------------------------
        # 原视觉
        # -----------------------------------------
        #
        # yolo
        # pose
        # face
        #
        # -----------------------------------------
        # 服装
        # -----------------------------------------
        #
        # clothing_detected
        # clothing_count
        # clothing_types
        # clothing_items
        #
        # -----------------------------------------
        # 行为
        # -----------------------------------------
        #
        # behavior_state
        # behavior_label
        # behavior_level
        # behavior_duration
        #
        # -----------------------------------------
        # 职业形象
        # -----------------------------------------
        #
        # appearance_state
        # appearance_label
        # appearance_level
        # appearance_clothing_types
        #

        result = {

            **combined_result,

            **behavior_result,

            **appearance_result,

        }


        return result


    # =====================================================
    # 异步处理
    # =====================================================

    async def process(
        self,
        image_bytes: bytes
    ):
        """
        异步处理一张 JPEG。

        FastAPI 本身是异步的，
        但是视觉检测属于同步 CPU 操作。

        所以：

        FastAPI
           ↓
        asyncio
           ↓
        ThreadPool
           ↓
        VisionDetector
           ↓
        ClothingDetector
           ↓
        BehaviorAnalyzer
           ↓
        AppearanceAnalyzer
        """

        loop = asyncio.get_running_loop()


        result = await loop.run_in_executor(
            self.executor,
            self._process_sync,
            image_bytes
        )


        return result


    # =====================================================
    # 关闭
    # =====================================================

    def close(self):
        """
        关闭 Worker。
        """


        # =================================================
        # 关闭 AppearanceAnalyzer
        # =================================================

        try:

            if self.appearance is not None:

                self.appearance.close()

        except Exception as e:

            print(
                "[VISION] "
                f"AppearanceAnalyzer 关闭异常: {e}"
            )


        # =================================================
        # 关闭 BehaviorAnalyzer
        # =================================================

        try:

            if self.behavior is not None:

                self.behavior.close()

        except Exception as e:

            print(
                "[VISION] "
                f"BehaviorAnalyzer 关闭异常: {e}"
            )


        # =================================================
        # 关闭 ClothingDetector
        # =================================================

        try:

            if self.clothing is not None:

                self.clothing.close()

        except Exception as e:

            print(
                "[VISION] "
                f"ClothingDetector 关闭异常: {e}"
            )


        # =================================================
        # 关闭 VisionDetector
        # =================================================

        try:

            if self.detector is not None:

                self.detector.close()

        except Exception as e:

            print(
                "[VISION] "
                f"VisionDetector 关闭异常: {e}"
            )


        # =================================================
        # 关闭线程池
        # =================================================

        try:

            self.executor.shutdown(
                wait=False,
                cancel_futures=True
            )

        except Exception as e:

            print(
                "[VISION] "
                f"线程池关闭异常: {e}"
            )


        print(
            "[VISION] VisionWorker 已关闭"
        )


# =========================================================
# 全局 Worker
# =========================================================
#
# 整个程序只创建一个：
#
# VisionDetector
# ClothingDetector
# BehaviorAnalyzer
# AppearanceAnalyzer
#
# 不会因为每一帧图片重新创建这些对象。
#
# YOLO / MediaPipe 模型也不会每帧重新加载。
#

vision_worker = VisionWorker()

