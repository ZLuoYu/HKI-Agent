"""智慧家政 AI 面试评估汇总器。

职责：
1. 汇总 Agent 招聘要求核验结果。
2. 汇总专业能力逐题评价。
3. 计算专业能力分维度百分比。
4. 计算招聘要求匹配度、硬性条件匹配度和综合岗位匹配度。
5. 汇总视觉观察结果，但视觉结果不参与评分。
6. 输出可以保存到 MySQL 的完整 JSON 报告。

注意：
当前维度分类采用关键词规则，权重属于试运行配置，
需要结合真实面试样本进行验证和调整。
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import math


class InterviewEvaluator:

    EVALUATION_VERSION = "2.4.0"

    REVIEW_EVENT_TYPES = {
        "phone_detected",
        "multiple_persons",
        "no_person",
        "face_lost",
        "looking_left",
        "looking_right",
        "looking_down",
        "looking_up",
    }

    DIMENSION_WEIGHTS = {
        "专业技能掌握": 0.30,
        "安全规范与风险识别": 0.25,
        "应急处理能力": 0.20,
        "服务沟通能力": 0.15,
        "情景判断能力": 0.10,
    }

    DIMENSION_KEYWORDS = {
        "安全规范与风险识别": [
            "安全",
            "风险",
            "隐患",
            "防护",
            "消毒",
            "卫生",
            "窒息",
            "噎食",
            "烫伤",
            "跌倒",
            "跌落",
            "感染",
            "误吸",
            "用药安全",
        ],
        "应急处理能力": [
            "应急",
            "急救",
            "突发",
            "紧急",
            "抢救",
            "心肺复苏",
            "昏迷",
            "抽搐",
            "发烧",
            "高热",
            "呛咳",
            "受伤",
            "意外",
        ],
        "服务沟通能力": [
            "沟通",
            "交流",
            "家属",
            "雇主",
            "反馈",
            "冲突",
            "情绪",
            "耐心",
            "服务",
            "隐私",
            "尊重",
            "意见",
        ],
        "情景判断能力": [
            "如果",
            "假如",
            "情景",
            "判断",
            "如何处理",
            "怎么办",
            "遇到",
            "发现",
            "面对",
            "选择",
            "分析",
        ],
        "专业技能掌握": [
            "护理",
            "喂养",
            "辅食",
            "洗澡",
            "沐浴",
            "睡眠",
            "母乳",
            "产妇",
            "婴幼儿",
            "新生儿",
            "育儿",
            "月子",
            "家务",
            "清洁",
            "烹饪",
            "营养",
            "抱姿",
            "拍嗝",
        ],
    }

    def __init__(self, max_recent_events: int = 200):

        self.max_recent_events = max(
            1,
            int(max_recent_events),
        )

        self.session_id = None
        self.started_at = self._now_iso()
        self.ended_at = None

        self.vision_frame_count = 0
        self.vision_processed_count = 0
        self.vision_dropped_count = 0

        self.latest_vision_result = {}

        self.behavior_state_counts = Counter()
        self.appearance_state_counts = Counter()
        self.clothing_type_counts = Counter()

        self._events_by_key = {}

    # =====================================================
    # 基础工具
    # =====================================================

    @staticmethod
    def _now_iso():

        return datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds")

    @staticmethod
    def _safe_int(value, default=0):

        try:
            number = int(value)
            return number if number >= 0 else default

        except (TypeError, ValueError, OverflowError):
            return default

    @staticmethod
    def _safe_float(value, default=None):

        try:
            number = float(value)

            if not math.isfinite(number):
                return default

            return number

        except (TypeError, ValueError, OverflowError):
            return default

    @staticmethod
    def _as_list(value):

        return value if isinstance(value, list) else []

    @staticmethod
    def _plain_dict(value):

        return value if isinstance(value, dict) else {}

    @staticmethod
    def _clamp_score(value):

        number = InterviewEvaluator._safe_float(value)

        if number is None:
            return None

        return round(
            max(0.0, min(100.0, number)),
            2,
        )

    # =====================================================
    # 会话初始化
    # =====================================================

    def start_session(self, session_id=None):

        self.session_id = session_id
        self.started_at = self._now_iso()
        self.ended_at = None

        self.vision_frame_count = 0
        self.vision_processed_count = 0
        self.vision_dropped_count = 0

        self.latest_vision_result = {}

        self.behavior_state_counts.clear()
        self.appearance_state_counts.clear()
        self.clothing_type_counts.clear()

        self._events_by_key.clear()

    # =====================================================
    # 视觉观察
    # =====================================================

    @staticmethod
    def _event_key(event):

        event_id = event.get("event_id")
        event_type = event.get(
            "event_type",
            "unknown",
        )

        timestamp = (
            InterviewEvaluator._safe_float(
                event.get("timestamp"),
                0.0,
            )
            or 0.0
        )

        if event_id is not None:
            return (
                "event_id",
                event_id,
                event_type,
            )

        return (
            "event_fallback",
            event_type,
            round(timestamp, 2),
            round(
                InterviewEvaluator._safe_float(
                    event.get("duration"),
                    0.0,
                ) or 0.0,
                1,
            ),
            InterviewEvaluator._safe_int(
                event.get("person_count"),
                0,
            ),
            InterviewEvaluator._safe_int(
                event.get("phone_count"),
                0,
            ),
        )

    def add_vision_result(self, result):

        if not isinstance(result, dict):
            return

        self.vision_frame_count += 1
        self.vision_processed_count += 1

        self.vision_dropped_count = max(
            self.vision_dropped_count,
            self._safe_int(
                result.get("dropped_count"),
                0,
            ),
        )

        self.latest_vision_result = deepcopy(result)

        behavior_state = result.get("behavior_state")

        if behavior_state:
            self.behavior_state_counts[
                str(behavior_state)
            ] += 1

        appearance_state = result.get("appearance_state")

        if appearance_state:
            self.appearance_state_counts[
                str(appearance_state)
            ] += 1

        clothing_types = result.get("clothing_types")

        if not isinstance(clothing_types, list):
            clothing_types = result.get(
                "appearance_clothing_types"
            )

        for clothing_type in self._as_list(clothing_types):

            if clothing_type:
                self.clothing_type_counts[
                    str(clothing_type)
                ] += 1

        events = []

        current_event = result.get("behavior_event")

        if isinstance(current_event, dict):
            events.append(current_event)

        events.extend(
            self._as_list(
                result.get("recent_events")
            )
        )

        for raw_event in events:

            if not isinstance(raw_event, dict):
                continue

            event = deepcopy(raw_event)

            key = self._event_key(event)

            self._events_by_key[key] = event

        if len(self._events_by_key) > self.max_recent_events:

            ordered = sorted(
                self._events_by_key.items(),
                key=lambda pair: (
                    self._safe_float(
                        pair[1].get("timestamp"),
                        0.0,
                    ) or 0.0
                ),
            )

            self._events_by_key = dict(
                ordered[-self.max_recent_events:]
            )

    def add_vision_message(self, message):

        if not isinstance(message, dict):
            return

        if message.get("type") not in (
            None,
            "vision_result",
        ):
            return

        self.add_vision_result(message)

        self.vision_frame_count = max(
            self.vision_frame_count,
            self._safe_int(
                message.get("frame_count"),
                0,
            ),
        )

        self.vision_processed_count = max(
            self.vision_processed_count,
            self._safe_int(
                message.get("processed_count"),
                0,
            ),
        )

        self.vision_dropped_count = max(
            self.vision_dropped_count,
            self._safe_int(
                message.get("dropped_count"),
                0,
            ),
        )

    def get_visual_summary(self):

        if (
            not self.latest_vision_result
            and self.vision_frame_count == 0
        ):

            return {
                "status": "not_available",
                "message": "本场面试没有收到可用的视觉检测结果。",
                "frame_count": 0,
                "processed_count": 0,
                "dropped_count": 0,
                "latest_observation": {},
                "behavior_state_frame_counts": {},
                "appearance_state_frame_counts": {},
                "observed_clothing_types": [],
                "events": [],
                "events_requiring_human_review": [],
                "scoring_policy": "视觉结果仅作为人工观察提醒，不参与候选人评分或推荐。",
            }

        all_events = sorted(
            self._events_by_key.values(),
            key=lambda event: (
                self._safe_float(
                    event.get("timestamp"),
                    0.0,
                ) or 0.0
            ),
        )

        review_events = [
            deepcopy(event)
            for event in all_events
            if event.get("event_type")
            in self.REVIEW_EVENT_TYPES
        ]

        latest = self.latest_vision_result

        latest_observation = {
            "person_count": latest.get("person_count"),
            "phone_count": latest.get("phone_count"),
            "behavior_state": latest.get("behavior_state"),
            "behavior_label": latest.get("behavior_label"),
            "behavior_level": latest.get("behavior_level"),
            "behavior_duration": latest.get("behavior_duration"),
            "appearance_state": latest.get("appearance_state"),
            "appearance_label": latest.get("appearance_label"),
            "appearance_level": latest.get("appearance_level"),
            "clothing_types": (
                latest.get("clothing_types")
                or latest.get("appearance_clothing_types")
                or []
            ),
        }

        return {
            "status": "available",
            "message": (
                "视觉模型输出仅作为辅助观察记录，"
                "单帧检测可能存在误报或漏报。"
            ),
            "frame_count": self.vision_frame_count,
            "processed_count": self.vision_processed_count,
            "dropped_count": self.vision_dropped_count,
            "latest_observation": latest_observation,
            "behavior_state_frame_counts": dict(
                self.behavior_state_counts
            ),
            "appearance_state_frame_counts": dict(
                self.appearance_state_counts
            ),
            "observed_clothing_types": [
                {
                    "type": name,
                    "frame_count": count,
                }
                for name, count
                in self.clothing_type_counts.most_common()
            ],
            "events": deepcopy(all_events),
            "events_requiring_human_review": review_events,
            "scoring_policy": (
                "视觉结果不参与候选人总分或推荐结论；"
                "检测到手机、持续偏头/低头、多人或未检测到人脸等事件仅作为人工复核线索。"
                "面部表情、单帧视线方向、外貌和衣着检测不计分。"
            ),
        }

    # =====================================================
    # 专业能力维度分类
    # =====================================================

    @classmethod
    def _classify_competency(cls, item):

        if not isinstance(item, dict):
            return "其他专业能力"

        text_parts = [
            item.get("competency", ""),
            item.get("question", ""),
            item.get("question_type", ""),
            item.get("difficulty", ""),
        ]

        text_parts.extend(
            cls._as_list(item.get("skills"))
        )

        text_parts.extend(
            cls._as_list(item.get("assessment_points"))
        )

        text_parts.extend(
            cls._as_list(item.get("covered_points"))
        )

        content = " ".join(
            str(part)
            for part in text_parts
            if part
        )

        # 优先级：安全、应急、沟通、情景、专业技能
        for dimension in (
            "安全规范与风险识别",
            "应急处理能力",
            "服务沟通能力",
            "情景判断能力",
            "专业技能掌握",
        ):

            keywords = cls.DIMENSION_KEYWORDS[dimension]

            if any(
                keyword in content
                for keyword in keywords
            ):
                return dimension

        return "其他专业能力"

    @classmethod
    def _build_dimension_scores(cls, competency_items, evaluation_standard=None):

        evaluation_standard = cls._plain_dict(evaluation_standard)
        standard_dimensions = cls._as_list(evaluation_standard.get("dimensions"))
        has_graph_assessments = any(
            isinstance(item, dict) and cls._as_list(item.get("criteria_evaluations"))
            for item in competency_items
        )
        if standard_dimensions and has_graph_assessments:
            return cls._build_graph_dimension_scores(
                competency_items,
                evaluation_standard,
            )

        grouped = {
            dimension: []
            for dimension in cls.DIMENSION_WEIGHTS
        }

        other_items = []

        for item in competency_items:

            if not isinstance(item, dict):
                continue

            score = cls._clamp_score(
                item.get("score")
            )

            if score is None:
                continue

            dimension = cls._classify_competency(item)

            normalized_item = {
                "competency": item.get(
                    "competency",
                    item.get("question", "未命名能力项"),
                ),
                "question": item.get("question"),
                "question_type": item.get("question_type"),
                "difficulty": item.get("difficulty"),
                "score": score,
                "evidence": item.get("evidence", ""),
                "comment": item.get("comment", ""),
                "covered_points": cls._as_list(item.get("covered_points")),
                "missing_points": cls._as_list(item.get("missing_points")),
                "assessment_points": cls._as_list(item.get("assessment_points")),
            }

            if dimension in grouped:
                grouped[dimension].append(
                    normalized_item
                )
            else:
                other_items.append(normalized_item)

        dimension_scores = {}
        weighted_total = 0.0
        available_weight = 0.0

        for dimension, weight in cls.DIMENSION_WEIGHTS.items():

            items = grouped[dimension]

            if not items:

                dimension_scores[dimension] = {
                    "score": None,
                    "weight": weight,
                    "question_count": 0,
                    "status": "not_assessed",
                    "items": [],
                }

                continue

            average = sum(
                item["score"]
                for item in items
            ) / len(items)

            average = round(average, 2)

            dimension_scores[dimension] = {
                "score": average,
                "weight": weight,
                "question_count": len(items),
                "status": "assessed",
                "items": items,
            }

            weighted_total += average * weight
            available_weight += weight

        if available_weight > 0:

            professional_score = round(
                weighted_total / available_weight,
                2,
            )

        else:
            professional_score = None

        dimension_scores["其他专业能力"] = {
            "score": (
                round(
                    sum(item["score"] for item in other_items)
                    / len(other_items),
                    2,
                )
                if other_items
                else None
            ),
            "weight": 0,
            "question_count": len(other_items),
            "status": (
                "assessed"
                if other_items
                else "not_assessed"
            ),
            "items": other_items,
            "note": "该分类暂不纳入五项核心维度加权。",
        }

        return {
            "professional_score": professional_score,
            "dimension_scores": dimension_scores,
            "available_weight": round(
                available_weight,
                4,
            ),
            "standard_id": None,
        }

    @classmethod
    def _build_graph_dimension_scores(cls, competency_items, evaluation_standard):
        """Aggregate criterion scores from versioned graph key points and weights."""
        standard = cls._plain_dict(evaluation_standard.get("standard"))
        dimensions = cls._as_list(evaluation_standard.get("dimensions"))
        criteria_by_id = {}
        for dimension in dimensions:
            if not isinstance(dimension, dict):
                continue
            for criterion in cls._as_list(dimension.get("criteria")):
                if isinstance(criterion, dict) and criterion.get("criterion_id"):
                    criteria_by_id[criterion["criterion_id"]] = (dimension, criterion)

        scores_by_criterion = {criterion_id: [] for criterion_id in criteria_by_id}
        scores_by_question = {}
        for question_index, item in enumerate(competency_items):
            if not isinstance(item, dict):
                continue
            for evaluation in cls._as_list(item.get("criteria_evaluations")):
                if not isinstance(evaluation, dict):
                    continue
                criterion_id = evaluation.get("criterion_id")
                pair = criteria_by_id.get(criterion_id)
                if not pair or evaluation.get("status") != "assessed":
                    continue
                dimension, criterion = pair
                point_records = cls._as_list(criterion.get("key_points"))
                point_weights = {
                    point.get("point_id"): cls._safe_float(point.get("weight"), 0.0) or 0.0
                    for point in point_records
                    if isinstance(point, dict) and point.get("point_id")
                }
                matched_ids = set(cls._as_list(evaluation.get("matched_point_ids")))
                missing_ids = set(cls._as_list(evaluation.get("missing_point_ids")))
                known_ids = set(point_weights)
                reported_ids = (matched_ids | missing_ids) & known_ids
                if point_weights and reported_ids:
                    denominator = sum(point_weights.values())
                    numerator = sum(
                        weight for point_id, weight in point_weights.items()
                        if point_id in matched_ids
                    )
                    score = round(numerator / denominator * 100, 2) if denominator else None
                    score_method = "weighted_key_point_coverage"
                else:
                    score = cls._clamp_score(evaluation.get("score"))
                    score_method = "model_rubric_score"
                if score is None:
                    continue
                evaluation.setdefault("model_score", evaluation.get("score"))
                evaluation["score"] = score
                evaluation["score_basis"] = score_method
                scores_by_criterion[criterion_id].append({
                    "question_index": question_index,
                    "question": item.get("question"),
                    "competency": item.get("competency"),
                    "score": score,
                    "score_method": score_method,
                    "evidence": evaluation.get("evidence") or item.get("evidence", ""),
                    "matched_point_ids": sorted(matched_ids),
                    "missing_point_ids": sorted(missing_ids),
                    "comment": item.get("comment", ""),
                })
                combined_weight = (
                    max(0.0, cls._safe_float(dimension.get("weight"), 0.0) or 0.0)
                    * max(0.0, cls._safe_float(criterion.get("weight"), 1.0) or 0.0)
                )
                scores_by_question.setdefault(question_index, []).append(
                    (score, combined_weight)
                )

        for question_index, scored_criteria in scores_by_question.items():
            item = competency_items[question_index]
            total_weight = sum(weight for _, weight in scored_criteria)
            graph_score = (
                round(sum(score * weight for score, weight in scored_criteria) / total_weight, 2)
                if total_weight > 0
                else round(sum(score for score, _ in scored_criteria) / len(scored_criteria), 2)
            )
            item.setdefault("model_score", item.get("score"))
            item["score"] = graph_score
            item["score_basis"] = "evaluation_graph_weighted_key_points"

        dimension_scores = {}
        weighted_total = 0.0
        available_dimension_weight = 0.0
        for dimension in dimensions:
            if not isinstance(dimension, dict):
                continue
            dimension_id = dimension.get("dimension_id")
            dimension_name = dimension.get("name") or dimension_id or "未命名维度"
            criterion_scores = []
            question_indices = set()
            criterion_details = []
            dimension_items_by_question = {}

            for criterion in cls._as_list(dimension.get("criteria")):
                if not isinstance(criterion, dict):
                    continue
                criterion_id = criterion.get("criterion_id")
                observations = scores_by_criterion.get(criterion_id, [])
                if not observations:
                    continue
                criterion_average = round(
                    sum(observation["score"] for observation in observations) / len(observations),
                    2,
                )
                criterion_weight = max(0.0, cls._safe_float(criterion.get("weight"), 1.0) or 0.0)
                criterion_scores.append((criterion_average, criterion_weight))
                criterion_details.append({
                    "criterion_id": criterion_id,
                    "name": criterion.get("name"),
                    "score": criterion_average,
                    "weight": criterion_weight,
                    "question_count": len(observations),
                    "key_points": cls._as_list(criterion.get("key_points")),
                    "observations": observations,
                })
                for observation in observations:
                    question_index = observation["question_index"]
                    question_indices.add(question_index)
                    dimension_items_by_question.setdefault(question_index, {
                        "question": observation.get("question"),
                        "competency": observation.get("competency"),
                        "criteria": [],
                    })["criteria"].append({
                        "criterion_id": criterion_id,
                        "criterion": criterion.get("name"),
                        "score": observation["score"],
                        "score_method": observation["score_method"],
                        "evidence": observation["evidence"],
                        "matched_point_ids": observation["matched_point_ids"],
                        "missing_point_ids": observation["missing_point_ids"],
                    })

            available_criterion_weight = sum(weight for _, weight in criterion_scores)
            dimension_score = (
                round(sum(score * weight for score, weight in criterion_scores) / available_criterion_weight, 2)
                if available_criterion_weight > 0 else None
            )
            dimension_weight = max(0.0, cls._safe_float(dimension.get("weight"), 0.0) or 0.0)
            assessed = dimension_score is not None
            dimension_scores[dimension_name] = {
                "dimension_id": dimension_id,
                "score": dimension_score,
                "weight": dimension_weight,
                "question_count": len(question_indices),
                "status": "assessed" if assessed else "not_assessed",
                "items": list(dimension_items_by_question.values()),
                "criteria": criterion_details,
            }
            if assessed:
                weighted_total += dimension_score * dimension_weight
                available_dimension_weight += dimension_weight

        professional_score = (
            round(weighted_total / available_dimension_weight, 2)
            if available_dimension_weight > 0 else None
        )
        return {
            "professional_score": professional_score,
            "dimension_scores": dimension_scores,
            "available_weight": round(available_dimension_weight, 4),
            "standard_id": standard.get("standard_id"),
        }

    # =====================================================
    # 招聘要求匹配度
    # =====================================================

    @classmethod
    def _build_requirement_summary(cls, result):

        details = cls._as_list(
            result.get("requirement_details")
        )

        if not details:
            details = cls._as_list(
                result.get("requirement_status")
            )

        if not details:
            details = cls._as_list(
                result.get("requirement_evaluations")
            )

        if not details:
            details = cls._as_list(
                result.get("requirements")
            )

        total = 0
        met = 0
        unmet = 0
        unverified = 0

        hard_total = 0
        hard_met = 0
        hard_unmet = 0
        hard_unverified = 0

        normalized_details = []
        resume_evidence = cls._plain_dict(result.get("resume_evidence"))
        certificate_materials = []
        certificate_materials.extend(cls._as_list(resume_evidence.get("certificates")))
        certificate_materials.extend(
            item for item in cls._as_list(resume_evidence.get("images"))
            if isinstance(item, dict) and item.get("category") == "certificate"
        )
        certificate_materials = certificate_materials[:10]

        for raw in details:

            if isinstance(raw, str):
                raw = {"requirement": raw}
            elif not isinstance(raw, dict):
                continue

            name = raw.get("requirement", raw.get("name"))
            if not name:
                continue

            total += 1

            status = str(
                raw.get("status", "unverified")
            ).lower()

            if status not in (
                "met",
                "unmet",
                "unverified",
            ):
                status = "unverified"

            hard = bool(
                raw.get("hard")
                or raw.get("is_hard")
                or raw.get("hard_requirement")
            )

            if status == "met":
                met += 1
            elif status == "unmet":
                unmet += 1
            else:
                unverified += 1

            if hard:

                hard_total += 1

                if status == "met":
                    hard_met += 1

                elif status == "unmet":
                    hard_unmet += 1

                else:
                    hard_unverified += 1

            normalized_details.append({
                "requirement": raw.get(
                    "requirement",
                    raw.get("name", "未命名招聘条件"),
                ),
                "type": raw.get("type"),
                "hard": hard,
                "status": status,
                "evidence": raw.get("evidence", ""),
                "confidence": raw.get("confidence"),
                "comment": raw.get("comment", ""),
                "resume_materials": (
                    deepcopy(certificate_materials)
                    if any(word in str(name) for word in ("证", "证书", "资质", "资格"))
                    else []
                ),
            })

        # 有条件时根据实际核验结果计算。
        # met 才算满足；unverified 不当作满足。
        requirement_percent = (
            round(met / total * 100, 2)
            if total > 0
            else cls._clamp_score(
                result.get("requirement_score")
                if result.get("requirement_score") is not None
                else result.get("requirement_match_percent")
            )
        )

        hard_percent = (
            round(hard_met / hard_total * 100, 2)
            if hard_total > 0
            else cls._clamp_score(
                result.get("hard_requirement_score")
                if result.get("hard_requirement_score") is not None
                else result.get("hard_requirement_percent")
            )
        )

        return {
            "requirement_match_percent": requirement_percent,
            "hard_requirement_percent": hard_percent,
            "requirement_statistics": {
                "total": total,
                "met": met,
                "unmet": unmet,
                "unverified": unverified,
            },
            "hard_requirement_statistics": {
                "total": hard_total,
                "met": hard_met,
                "unmet": hard_unmet,
                "unverified": hard_unverified,
            },
            "requirement_details": normalized_details,
            "unmet_hard_requirements": [
                item
                for item in normalized_details
                if item["hard"] and item["status"] == "unmet"
            ],
            "unverified_hard_requirements": [
                item
                for item in normalized_details
                if item["hard"] and item["status"] == "unverified"
            ],
        }

    # =====================================================
    # 综合评估
    # =====================================================

    def build_final_evaluation(
        self,
        agent: Any,
        base_evaluation: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:

        if base_evaluation is None:

            if (
                agent is None
                or not hasattr(
                    agent,
                    "generate_final_evaluation",
                )
            ):
                raise ValueError(
                    "必须提供 base_evaluation 或有效的 Agent 实例"
                )

            base_evaluation = agent.generate_final_evaluation()

        if not isinstance(base_evaluation, dict):
            raise TypeError(
                "base_evaluation 必须是字典"
            )

        result = deepcopy(base_evaluation)

        # -------------------------------------------------
        # 1. 招聘要求
        # -------------------------------------------------

        requirement_summary = (
            self._build_requirement_summary(result)
        )

        requirement_score = (
            requirement_summary[
                "requirement_match_percent"
            ]
        )

        hard_requirement_score = (
            requirement_summary[
                "hard_requirement_percent"
            ]
        )

        # -------------------------------------------------
        # 2. 专业能力
        # -------------------------------------------------

        competency_items = self._as_list(
            result.get("competency_evaluations")
        )

        if not competency_items and agent is not None:

            competency_items = self._as_list(
                getattr(
                    agent,
                    "competency_evaluations",
                    [],
                )
            )

        professional_summary = (
            self._build_dimension_scores(
                competency_items,
                result.get("evaluation_standard"),
            )
        )

        professional_score = (
            professional_summary[
                "professional_score"
            ]
        )

        # -------------------------------------------------
        # 3. 综合岗位匹配度
        # -------------------------------------------------

        overall_score = None

        if (
            requirement_score is not None
            and professional_score is not None
        ):

            overall_score = round(
                requirement_score * 0.30
                + professional_score * 0.70,
                2,
            )

        # -------------------------------------------------
        # 4. 推荐结论
        # -------------------------------------------------

        recommendation = result.get(
            "recommendation",
            "待人工复核",
        )

        hard_stats = requirement_summary[
            "hard_requirement_statistics"
        ]

        if hard_stats["unmet"] > 0:

            recommendation = "不推荐"

        elif (
            hard_stats["unverified"] > 0
            or professional_score is None
            or requirement_score is None
            or overall_score is None
            or overall_score < 60
        ):

            recommendation = "待人工复核"

        elif overall_score >= 85:

            recommendation = "强烈推荐"

        elif overall_score >= 75:

            recommendation = "推荐"

        elif overall_score >= 60:

            recommendation = "建议复核"

        else:

            recommendation = "不推荐"

        # -------------------------------------------------
        # 5. 优势与风险
        # -------------------------------------------------

        strengths = self._as_list(
            result.get("strengths")
        )

        risks = self._as_list(
            result.get("risks") or result.get("risk_items")
        )

        # 将逐题分数转成可浏览的汇总线索，保留原始题目、证据和评语供复核。
        for item in competency_items:
            if not isinstance(item, dict):
                continue
            score = self._clamp_score(item.get("score"))
            label = item.get("competency") or item.get("question") or "专业能力"
            if score is None:
                continue
            if score >= 80:
                strengths.append(f"{label}：{score:.1f}%，表现较好。")
            elif score < 60:
                risks.append(f"{label}：{score:.1f}%，低于复核参考线；详见逐题评价。")

        if professional_summary["dimension_scores"]:

            for dimension, item in (
                professional_summary["dimension_scores"].items()
            ):

                score = item.get("score")

                if score is None:
                    continue

                if dimension == "其他专业能力":
                    continue

                if score >= 85:

                    strengths.append(
                        f"{dimension}表现较好，评价为{score:.2f}%"
                    )

                elif score < 60:

                    risks.append(
                        f"{dimension}有待加强，评价为{score:.2f}%"
                    )

        for item in requirement_summary[
            "unmet_hard_requirements"
        ]:

            risks.append(
                "硬性条件未满足："
                + str(item.get("requirement"))
            )

        for item in requirement_summary[
            "unverified_hard_requirements"
        ]:

            risks.append(
                "硬性条件尚未核实："
                + str(item.get("requirement"))
            )

        # 去重并保持原顺序
        strengths = list(dict.fromkeys(
            str(item)
            for item in strengths
            if item
        ))

        risks = list(dict.fromkeys(
            str(item)
            for item in risks
            if item
        ))

        # -------------------------------------------------
        # 6. 最终结论
        # -------------------------------------------------

        conclusion = result.get(
            "interview_conclusion"
        )

        if not conclusion:

            if recommendation == "不推荐":

                conclusion = (
                    "候选人存在未满足的硬性招聘条件，"
                    "建议结合具体核验记录审慎决定是否录用。"
                )

            elif recommendation == "待人工复核":

                conclusion = (
                    "当前部分招聘条件或专业能力信息尚不充分，"
                    "建议补充核实后再作录用决定。"
                )

            else:

                conclusion = (
                    f"候选人综合岗位匹配度为"
                    f"{overall_score:.2f}%，"
                    f"建议结合岗位实际需求及人工面试意见作出决定。"
                )

        # -------------------------------------------------
        # 7. 视觉观察
        # -------------------------------------------------

        visual_summary = self.get_visual_summary()

        human_review_required = bool(
            visual_summary.get(
                "events_requiring_human_review"
            )
        )

        self.ended_at = self._now_iso()

        # -------------------------------------------------
        # 8. 输出完整报告
        # -------------------------------------------------

        result.update({

            "evaluation_version": self.EVALUATION_VERSION,

            "session_id": (
                session_id or self.session_id
            ),

            "interview_time": {
                "started_at": self.started_at,
                "ended_at": self.ended_at,
            },

            # 四类核心百分比
            "overall_match_percent": overall_score,

            "requirement_match_percent": requirement_score,

            "hard_requirement_percent": hard_requirement_score,

            "professional_match_percent": professional_score,

            # 兼容旧前端字段
            "overall_score": overall_score,

            "requirement_score": requirement_score,

            "hard_requirement_score": hard_requirement_score,

            "professional_score": professional_score,

            "recruitment_match_score": requirement_score,

            # 结构化明细
            "requirement_details": (
                requirement_summary["requirement_details"]
            ),

            "requirement_statistics": (
                requirement_summary["requirement_statistics"]
            ),

            "hard_requirement_statistics": (
                requirement_summary["hard_requirement_statistics"]
            ),

            "unmet_hard_requirements": (
                requirement_summary["unmet_hard_requirements"]
            ),

            "unverified_hard_requirements": (
                requirement_summary["unverified_hard_requirements"]
            ),

            "dimension_scores": (
                professional_summary["dimension_scores"]
            ),

            "competency_details": competency_items,

            "competency_evaluations": competency_items,

            "resume_evidence": self._plain_dict(
                result.get("resume_evidence")
            ),

            # 推荐及总结
            "recommendation": recommendation,

            "interview_conclusion": conclusion,

            "strengths": strengths,

            "risks": risks,

            # 权重说明
            "score_breakdown": {
                "requirement_weight": 0.30,
                "professional_weight": 0.70,
                "dimension_weights": {
                    (item.get("dimension_id") or name): item.get("weight", 0)
                    for name, item in professional_summary["dimension_scores"].items()
                    if isinstance(item, dict) and name != "其他专业能力"
                },
                "evaluation_standard_id": professional_summary.get("standard_id"),
                "requirement_score": requirement_score,
                "professional_score": professional_score,
                "overall_score": overall_score,
                "note": (
                    "综合岗位匹配度采用招聘要求匹配度30%、专业能力匹配度70%的试运行权重。"
                    + (
                        "专业能力维度和逐题关键点按本次评估标准图谱加权；"
                        "标准版本：" + str(professional_summary.get("standard_id")) + "。"
                        if professional_summary.get("standard_id")
                        else "专业能力维度使用内置兼容权重。"
                    )
                    + "缺失数据不按零分或满分处理；专业能力只对已评估维度重新归一化。"
                    + "岗位维度权重以及招聘/专业能力总权重尚未经过真实业务样本校准。"
                ),
            },

            # 视觉结果只作为人工观察
            "visual_assessment": visual_summary,

            "human_review_required": human_review_required,

            "human_review_note": (
                "存在需要人工复核的视觉观察事件。"
                "请结合完整面试过程核实，"
                "不得仅凭视觉模型结果直接认定候选人违规或淘汰。"
                if human_review_required
                else (
                    "未汇总到需要人工复核的视觉事件。"
                    "这不代表模型已经证明不存在相关行为。"
                )
            ),

        })

        return result

    # =====================================================
    # 状态导出
    # =====================================================

    def to_dict(self):

        return {
            "session_id": self.session_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "vision_summary": self.get_visual_summary(),
        }
