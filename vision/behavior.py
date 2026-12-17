"""
vision/behavior.py

多帧行为分析器。

功能：

1. 根据 VisionDetector 连续检测结果判断当前面试状态
2. 对瞬时异常进行过滤
3. 对持续异常进行计时
4. 生成行为事件
5. 对行为事件进行冷却
6. 保存最近行为事件历史
7. 支持状态恢复
8. 为后续 AI 面试官提供结构化行为信息

当前支持：

- normal
- looking_left
- looking_right
- looking_down
- looking_up
- phone_detected
- multiple_persons
- no_person
- face_lost

注意：

本模块只描述视觉上观察到的行为，
不会直接将某种行为定义为作弊。
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Dict, List, Optional


class BehaviorAnalyzer:

    # =========================================================
    # 持续时间阈值
    # =========================================================

    SIDE_LOOK_TRIGGER_SECONDS = 2.0

    DOWN_LOOK_TRIGGER_SECONDS = 1.5

    UP_LOOK_TRIGGER_SECONDS = 2.0

    PHONE_TRIGGER_SECONDS = 1.5

    MULTI_PERSON_TRIGGER_SECONDS = 1.0

    NO_PERSON_TRIGGER_SECONDS = 1.5

    FACE_LOST_TRIGGER_SECONDS = 2.0

    # =========================================================
    # 事件冷却
    # =========================================================

    EVENT_COOLDOWN_SECONDS = {
        "looking_left": 5.0,
        "looking_right": 5.0,
        "looking_down": 5.0,
        "looking_up": 5.0,
        "phone_detected": 5.0,
        "multiple_persons": 5.0,
        "no_person": 5.0,
        "face_lost": 5.0,
    }

    # =========================================================
    # 头部方向阈值
    # =========================================================

    YAW_THRESHOLD = 15.0

    # 根据你这次实际测试结果重新调整
    #
    # 正常：
    # pitch 大约 0 ~ 8
    #
    # 低头：
    # pitch >= 8
    #
    # 抬头：
    # pitch <= -10
    #
    PITCH_DOWN_THRESHOLD = 8.0
    PITCH_UP_THRESHOLD = -10.0

    # =========================================================
    # 方向稳定判断
    # =========================================================

    DIRECTION_HISTORY_SIZE = 5

    DIRECTION_MIN_MATCH_COUNT = 3

    # =========================================================
    # 事件历史
    # =========================================================

    MAX_EVENT_HISTORY = 50

    # =========================================================
    # 状态名称
    # =========================================================

    STATE_LABELS = {
        "initializing": "初始化中",
        "normal": "正常面试",

        "looking_left": "疑似持续看向左侧",
        "looking_right": "疑似持续看向右侧",

        "looking_down": "疑似持续低头",
        "looking_up": "疑似持续抬头",

        "phone_detected": "检测到手机",

        "multiple_persons": "检测到多人",

        "no_person": "暂未检测到人员",

        "face_lost": "暂未检测到面部",
    }

    STATE_LEVELS = {
        "initializing": "info",
        "normal": "normal",

        "looking_left": "notice",
        "looking_right": "notice",

        "looking_down": "notice",
        "looking_up": "notice",

        "phone_detected": "warning",

        "multiple_persons": "warning",

        "no_person": "notice",

        "face_lost": "notice",
    }

    # =========================================================
    # 初始化
    # =========================================================

    def __init__(self):

        print("[BEHAVIOR] 初始化行为分析器")

        # 当前状态
        self.current_state = "initializing"

        # 当前状态开始时间
        self.state_start_time: Optional[float] = None

        # 上一次分析时间
        self.last_update_time: Optional[float] = None

        # -----------------------------------------------------
        # 各行为开始时间
        # -----------------------------------------------------

        self.left_start_time: Optional[float] = None
        self.right_start_time: Optional[float] = None

        self.down_start_time: Optional[float] = None
        self.up_start_time: Optional[float] = None

        self.phone_start_time: Optional[float] = None

        self.multi_person_start_time: Optional[float] = None

        self.no_person_start_time: Optional[float] = None

        self.face_lost_start_time: Optional[float] = None

        # -----------------------------------------------------
        # 方向历史
        # -----------------------------------------------------

        self.direction_history = deque(
            maxlen=self.DIRECTION_HISTORY_SIZE
        )

        # -----------------------------------------------------
        # 行为事件历史
        # -----------------------------------------------------

        self.event_history = deque(
            maxlen=self.MAX_EVENT_HISTORY
        )

        # 最近一次事件时间
        self.last_event_time: Dict[str, float] = {}

        # 总事件数量
        self.total_event_count = 0

        # 最近一次视觉结果
        self.last_result: Optional[Dict[str, Any]] = None

        print("[BEHAVIOR] 行为分析器初始化完成")

    # =========================================================
    # 基础工具
    # =========================================================

    @staticmethod
    def _safe_float(
        value: Any,
        default: float = 0.0
    ) -> float:

        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _safe_int(
        value: Any,
        default: int = 0
    ) -> int:

        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    # =========================================================
    # 时间
    # =========================================================

    @staticmethod
    def _now() -> float:

        return time.monotonic()

    # =========================================================
    # 获取头部方向
    # =========================================================

    def _get_direction(
        self,
        vision_result: Dict[str, Any]
    ) -> str:

        direction = vision_result.get(
            "head_direction",
            "unknown"
        )

        if isinstance(direction, str):
            direction = direction.lower().strip()

        yaw = self._safe_float(
            vision_result.get("head_yaw"),
            0.0
        )

        pitch = self._safe_float(
            vision_result.get("head_pitch"),
            0.0
        )

        face_detected = bool(
            vision_result.get(
                "face_detected",
                False
            )
        )

        # -----------------------------------------------------
        # 没检测到脸
        # -----------------------------------------------------

        if not face_detected:

            return "unknown"

        # -----------------------------------------------------
        # 重要修正：
        #
        # pitch 优先处理上下方向。
        #
        # 因为 FaceDetector 有时会返回：
        #
        # direction = forward
        # pitch = 10 ~ 15
        #
        # 这种情况下实际上已经出现明显低头趋势。
        # -----------------------------------------------------

        if pitch >= self.PITCH_DOWN_THRESHOLD:

            return "down"

        if pitch <= self.PITCH_UP_THRESHOLD:

            return "up"

        # -----------------------------------------------------
        # 左右方向
        # -----------------------------------------------------

        if yaw <= -self.YAW_THRESHOLD:

            return "left"

        if yaw >= self.YAW_THRESHOLD:

            return "right"

        # -----------------------------------------------------
        # FaceDetector 自身结果
        # -----------------------------------------------------

        if direction in {
            "forward",
            "left",
            "right",
            "down",
            "up",
        }:

            return direction

        return "unknown"

    # =========================================================
    # 稳定方向
    # =========================================================

    def _stable_direction(
        self,
        direction: str
    ) -> str:

        self.direction_history.append(
            direction
        )

        valid = [
            item
            for item in self.direction_history
            if item != "unknown"
        ]

        if not valid:

            return "unknown"

        counts: Dict[str, int] = {}

        for item in valid:

            counts[item] = (
                counts.get(item, 0) + 1
            )

        stable_direction = max(
            counts,
            key=counts.get
        )

        # -----------------------------------------------------
        # 达到多数票
        # -----------------------------------------------------

        if (
            counts[stable_direction]
            >= self.DIRECTION_MIN_MATCH_COUNT
        ):

            return stable_direction

        # 如果没有达到稳定条件，
        # 返回当前帧方向
        return direction

    # =========================================================
    # 计算持续时间
    # =========================================================

    @staticmethod
    def _duration_from(
        start_time: Optional[float],
        now: float
    ) -> float:

        if start_time is None:

            return 0.0

        return max(
            0.0,
            now - start_time
        )

    # =========================================================
    # 更新行为计时器
    # =========================================================

    @staticmethod
    def _update_timer(
        condition: bool,
        start_time: Optional[float],
        now: float
    ):

        if condition:

            if start_time is None:

                return now

            return start_time

        return None

    # =========================================================
    # 判断行为是否达到触发阈值
    # =========================================================

    def _triggered(
        self,
        start_time: Optional[float],
        threshold: float,
        now: float
    ) -> bool:

        if start_time is None:

            return False

        return (
            now - start_time
            >= threshold
        )

    # =========================================================
    # 获取指定状态对应的行为开始时间
    # =========================================================

    def _get_behavior_start_time(
        self,
        state: str
    ) -> Optional[float]:

        mapping = {

            "looking_left":
                self.left_start_time,

            "looking_right":
                self.right_start_time,

            "looking_down":
                self.down_start_time,

            "looking_up":
                self.up_start_time,

            "phone_detected":
                self.phone_start_time,

            "multiple_persons":
                self.multi_person_start_time,

            "no_person":
                self.no_person_start_time,

            "face_lost":
                self.face_lost_start_time,
        }

        return mapping.get(state)

    # =========================================================
    # 判断事件是否处于冷却
    # =========================================================

    def _event_in_cooldown(
        self,
        event_type: str,
        now: float
    ) -> bool:

        last_time = self.last_event_time.get(
            event_type
        )

        if last_time is None:

            return False

        cooldown = self.EVENT_COOLDOWN_SECONDS.get(
            event_type,
            5.0
        )

        return (
            now - last_time
            < cooldown
        )

    # =========================================================
    # 创建行为事件
    # =========================================================

    def _create_event(
        self,
        event_type: str,
        label: str,
        level: str,
        duration: float,
        now: float,
        vision_result: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:

        # -----------------------------------------------------
        # 冷却
        # -----------------------------------------------------

        if self._event_in_cooldown(
            event_type,
            now
        ):

            return None

        self.total_event_count += 1

        self.last_event_time[
            event_type
        ] = now

        event = {

            "event_id":
                self.total_event_count,

            "event_type":
                event_type,

            "event_label":
                label,

            "event_level":
                level,

            "duration":
                round(
                    max(
                        0.0,
                        duration
                    ),
                    2
                ),

            "timestamp":
                time.time(),

            "person_count":
                self._safe_int(
                    vision_result.get(
                        "person_count"
                    ),
                    0
                ),

            "phone_count":
                self._safe_int(
                    vision_result.get(
                        "phone_count"
                    ),
                    0
                ),

            "head_direction":
                vision_result.get(
                    "head_direction",
                    "unknown"
                ),

            "head_yaw":
                self._safe_float(
                    vision_result.get(
                        "head_yaw"
                    ),
                    0.0
                ),

            "head_pitch":
                self._safe_float(
                    vision_result.get(
                        "head_pitch"
                    ),
                    0.0
                ),
        }

        self.event_history.append(
            event
        )

        print(
            "[BEHAVIOR EVENT] "
            f"{label} | "
            f"type={event_type} | "
            f"duration={event['duration']:.1f}s"
        )

        return event

    # =========================================================
    # 设置状态
    # =========================================================

    def _set_state(
        self,
        state: str,
        now: float
    ) -> bool:

        if state == self.current_state:

            return False

        old_state = self.current_state

        self.current_state = state

        self.state_start_time = now

        print(
            "[BEHAVIOR] 状态变化: "
            f"{old_state} -> {state}"
        )

        return True

    # =========================================================
    # 判断当前状态
    # =========================================================

    def _determine_state(
        self,
        vision_result: Dict[str, Any],
        stable_direction: str,
        now: float
    ) -> str:

        person_count = self._safe_int(
            vision_result.get(
                "person_count"
            ),
            0
        )

        phone_count = self._safe_int(
            vision_result.get(
                "phone_count"
            ),
            0
        )

        face_detected = bool(
            vision_result.get(
                "face_detected",
                False
            )
        )

        # =====================================================
        # 1. 无人
        # =====================================================

        if self._triggered(
            self.no_person_start_time,
            self.NO_PERSON_TRIGGER_SECONDS,
            now
        ):

            return "no_person"

        # =====================================================
        # 2. 多人
        # =====================================================

        if self._triggered(
            self.multi_person_start_time,
            self.MULTI_PERSON_TRIGGER_SECONDS,
            now
        ):

            return "multiple_persons"

        # =====================================================
        # 3. 手机
        # =====================================================

        if self._triggered(
            self.phone_start_time,
            self.PHONE_TRIGGER_SECONDS,
            now
        ):

            return "phone_detected"

        # =====================================================
        # 4. 人脸丢失
        # =====================================================

        if (
            person_count > 0
            and
            self._triggered(
                self.face_lost_start_time,
                self.FACE_LOST_TRIGGER_SECONDS,
                now
            )
        ):

            return "face_lost"

        # =====================================================
        # 5. 左看
        # =====================================================

        if self._triggered(
            self.left_start_time,
            self.SIDE_LOOK_TRIGGER_SECONDS,
            now
        ):

            return "looking_left"

        # =====================================================
        # 6. 右看
        # =====================================================

        if self._triggered(
            self.right_start_time,
            self.SIDE_LOOK_TRIGGER_SECONDS,
            now
        ):

            return "looking_right"

        # =====================================================
        # 7. 低头
        # =====================================================

        if self._triggered(
            self.down_start_time,
            self.DOWN_LOOK_TRIGGER_SECONDS,
            now
        ):

            return "looking_down"

        # =====================================================
        # 8. 抬头
        # =====================================================

        if self._triggered(
            self.up_start_time,
            self.UP_LOOK_TRIGGER_SECONDS,
            now
        ):

            return "looking_up"

        # =====================================================
        # 9. 正常
        # =====================================================

        return "normal"

    # =========================================================
    # 主分析函数
    # =========================================================

    def analyze(
        self,
        vision_result: Dict[str, Any]
    ) -> Dict[str, Any]:

        now = self._now()

        self.last_update_time = now

        self.last_result = vision_result

        # =====================================================
        # 基础信息
        # =====================================================

        person_count = self._safe_int(
            vision_result.get(
                "person_count"
            ),
            0
        )

        phone_count = self._safe_int(
            vision_result.get(
                "phone_count"
            ),
            0
        )

        face_detected = bool(
            vision_result.get(
                "face_detected",
                False
            )
        )

        # =====================================================
        # 当前头部方向
        # =====================================================

        direction = self._get_direction(
            vision_result
        )

        stable_direction = self._stable_direction(
            direction
        )

        # =====================================================
        # 更新无人计时
        # =====================================================

        self.no_person_start_time = self._update_timer(
            condition=(
                person_count <= 0
            ),
            start_time=self.no_person_start_time,
            now=now
        )

        # =====================================================
        # 更新多人计时
        # =====================================================

        self.multi_person_start_time = self._update_timer(
            condition=(
                person_count >= 2
            ),
            start_time=self.multi_person_start_time,
            now=now
        )

        # =====================================================
        # 更新手机计时
        # =====================================================

        self.phone_start_time = self._update_timer(
            condition=(
                phone_count > 0
            ),
            start_time=self.phone_start_time,
            now=now
        )

        # =====================================================
        # 更新人脸丢失
        # =====================================================

        self.face_lost_start_time = self._update_timer(
            condition=(
                person_count > 0
                and
                not face_detected
            ),
            start_time=self.face_lost_start_time,
            now=now
        )

        # =====================================================
        # 左看
        # =====================================================

        self.left_start_time = self._update_timer(
            condition=(
                person_count > 0
                and
                face_detected
                and
                stable_direction == "left"
            ),
            start_time=self.left_start_time,
            now=now
        )

        # =====================================================
        # 右看
        # =====================================================

        self.right_start_time = self._update_timer(
            condition=(
                person_count > 0
                and
                face_detected
                and
                stable_direction == "right"
            ),
            start_time=self.right_start_time,
            now=now
        )

        # =====================================================
        # 低头
        # =====================================================

        self.down_start_time = self._update_timer(
            condition=(
                person_count > 0
                and
                face_detected
                and
                stable_direction == "down"
            ),
            start_time=self.down_start_time,
            now=now
        )

        # =====================================================
        # 抬头
        # =====================================================

        self.up_start_time = self._update_timer(
            condition=(
                person_count > 0
                and
                face_detected
                and
                stable_direction == "up"
            ),
            start_time=self.up_start_time,
            now=now
        )

        # =====================================================
        # 判断新的状态
        # =====================================================

        new_state = self._determine_state(
            vision_result=vision_result,
            stable_direction=stable_direction,
            now=now
        )

        old_state = self.current_state

        state_changed = (
            new_state != old_state
        )

        behavior_event = None

        # =====================================================
        # 状态发生变化
        # =====================================================

        if state_changed:

            # -------------------------------------------------
            # 关键修正：
            #
            # 不再使用 previous normal 状态的 duration。
            #
            # 而是直接获取“异常行为自己的开始时间”。
            #
            # 例如：
            #
            # right_start_time = 2秒前
            #
            # 那么事件 duration 就应该约 2秒，
            # 而不是 normal 持续了 7秒。
            # -------------------------------------------------

            behavior_start_time = (
                self._get_behavior_start_time(
                    new_state
                )
            )

            behavior_duration = (
                self._duration_from(
                    behavior_start_time,
                    now
                )
            )

            # -------------------------------------------------
            # 设置新状态
            # -------------------------------------------------

            self._set_state(
                new_state,
                now
            )

            # -------------------------------------------------
            # 异常状态生成事件
            # -------------------------------------------------

            if new_state in {
                "looking_left",
                "looking_right",
                "looking_down",
                "looking_up",
                "phone_detected",
                "multiple_persons",
                "no_person",
                "face_lost",
            }:

                behavior_event = self._create_event(
                    event_type=new_state,

                    label=self.STATE_LABELS.get(
                        new_state,
                        new_state
                    ),

                    level=self.STATE_LEVELS.get(
                        new_state,
                        "notice"
                    ),

                    duration=behavior_duration,

                    now=now,

                    vision_result=vision_result
                )

        # =====================================================
        # 当前状态持续时间
        # =====================================================

        state_duration = self._duration_from(
            self.state_start_time,
            now
        )

        # =====================================================
        # 构建结果
        # =====================================================

        result = {

            # -------------------------------------------------
            # 当前状态
            # -------------------------------------------------

            "behavior_state":
                self.current_state,

            "behavior_label":
                self.STATE_LABELS.get(
                    self.current_state,
                    self.current_state
                ),

            "behavior_level":
                self.STATE_LEVELS.get(
                    self.current_state,
                    "notice"
                ),

            "behavior_duration":
                round(
                    state_duration,
                    2
                ),

            # -------------------------------------------------
            # 当前是否发生事件
            # -------------------------------------------------

            "behavior_event":
                behavior_event,

            # -------------------------------------------------
            # 状态变化
            # -------------------------------------------------

            "state_changed":
                state_changed,

            "previous_state":
                old_state
                if state_changed
                else self.current_state,

            # -------------------------------------------------
            # 方向
            # -------------------------------------------------

            "stable_direction":
                stable_direction,

            # -------------------------------------------------
            # 事件统计
            # -------------------------------------------------

            "event_count":
                self.total_event_count,

            "recent_events":
                list(
                    self.event_history
                ),

            # -------------------------------------------------
            # 各行为持续时间
            # -------------------------------------------------

            "left_duration":
                round(
                    self._duration_from(
                        self.left_start_time,
                        now
                    ),
                    2
                ),

            "right_duration":
                round(
                    self._duration_from(
                        self.right_start_time,
                        now
                    ),
                    2
                ),

            "down_duration":
                round(
                    self._duration_from(
                        self.down_start_time,
                        now
                    ),
                    2
                ),

            "up_duration":
                round(
                    self._duration_from(
                        self.up_start_time,
                        now
                    ),
                    2
                ),

            "phone_duration":
                round(
                    self._duration_from(
                        self.phone_start_time,
                        now
                    ),
                    2
                ),

            "multi_person_duration":
                round(
                    self._duration_from(
                        self.multi_person_start_time,
                        now
                    ),
                    2
                ),

            "no_person_duration":
                round(
                    self._duration_from(
                        self.no_person_start_time,
                        now
                    ),
                    2
                ),

            "face_lost_duration":
                round(
                    self._duration_from(
                        self.face_lost_start_time,
                        now
                    ),
                    2
                ),
        }

        # =====================================================
        # 加入原始 Vision 数据
        # =====================================================

        result.update(
            vision_result
        )

        return result

    # =========================================================
    # 最近事件
    # =========================================================

    def get_recent_events(
        self,
        limit: int = 10
    ) -> List[Dict[str, Any]]:

        if limit <= 0:

            return []

        events = list(
            self.event_history
        )

        return events[-limit:]

    # =========================================================
    # 事件统计
    # =========================================================

    def get_event_statistics(
        self
    ) -> Dict[str, Any]:

        statistics = {
            "total": self.total_event_count
        }

        for event in self.event_history:

            event_type = event.get(
                "event_type",
                "unknown"
            )

            statistics[event_type] = (
                statistics.get(
                    event_type,
                    0
                )
                + 1
            )

        return statistics

    # =========================================================
    # 当前状态
    # =========================================================

    def get_current_state(
        self
    ) -> Dict[str, Any]:

        now = self._now()

        return {

            "behavior_state":
                self.current_state,

            "behavior_label":
                self.STATE_LABELS.get(
                    self.current_state,
                    self.current_state
                ),

            "behavior_level":
                self.STATE_LEVELS.get(
                    self.current_state,
                    "notice"
                ),

            "behavior_duration":
                round(
                    self._duration_from(
                        self.state_start_time,
                        now
                    ),
                    2
                ),

            "event_count":
                self.total_event_count,
        }

    # =========================================================
    # 重置
    # =========================================================

    def reset(self):

        print(
            "[BEHAVIOR] 重置行为分析器"
        )

        self.current_state = "initializing"

        self.state_start_time = None

        self.last_update_time = None

        # 行为计时器
        self.left_start_time = None
        self.right_start_time = None

        self.down_start_time = None
        self.up_start_time = None

        self.phone_start_time = None

        self.multi_person_start_time = None

        self.no_person_start_time = None

        self.face_lost_start_time = None

        # 历史
        self.direction_history.clear()

        self.event_history.clear()

        # 事件
        self.last_event_time.clear()

        self.total_event_count = 0

        self.last_result = None

    # =========================================================
    # 关闭
    # =========================================================

    def close(self):

        self.reset()

        print(
            "[BEHAVIOR] 行为分析器已关闭"
        )


# =============================================================
# 独立测试
# =============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("BehaviorAnalyzer 独立测试")
    print("=" * 60)

    analyzer = BehaviorAnalyzer()

    normal_result = {

        "success": True,

        "person_detected": True,
        "person_count": 1,

        "phone_detected": False,
        "phone_count": 0,

        "face_detected": True,
        "face_count": 1,

        "head_direction": "forward",

        "head_yaw": 0.0,

        "head_pitch": 3.0,

        "head_confidence": 0.9,
    }

    result = analyzer.analyze(
        normal_result
    )

    print("\n[TEST] 正常状态：")
    print(result)

    print("\n[TEST] 当前状态：")
    print(
        analyzer.get_current_state()
    )

    print("\n[TEST] 最近事件：")
    print(
        analyzer.get_recent_events()
    )

    print("\n[TEST] 事件统计：")
    print(
        analyzer.get_event_statistics()
    )

    analyzer.close()

    print(
        "\n[TEST] BehaviorAnalyzer 测试完成"
    )