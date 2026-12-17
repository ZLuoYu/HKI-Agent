import json
import os
import re
import random
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from openai import OpenAI
from knowledge.neo4j_client import Neo4jClient
load_dotenv()
class HousekeepingAgent:
    """
    智慧家政 AI 面试官。
    招聘要求核验：由智能体结合 Qwen 进行分析。
    专业能力考核：优先使用 Neo4j 中的 InterviewQuestion 题库。
    最终评价：综合招聘条件核验和专业能力评分。
    """
    def __init__(self):
        api_key = (
            os.getenv("DASHSCOPE_API_KEY")
            or os.getenv("QWEN_API_KEY")
        )
        if not api_key:
            raise ValueError(
                "没有读取到 DASHSCOPE_API_KEY，"
                "请检查项目根目录的 .env 文件"
            )
        self.client = OpenAI(
            api_key=api_key,
            base_url=os.getenv(
                "DASHSCOPE_BASE_URL",
                "https://dashscope.aliyuncs.com/compatible-mode/v1"
            )
        )
        self.model = os.getenv(
            "QWEN_MODEL",
            "qwen-plus"
        )
        self.neo4j = Neo4jClient()
        # 岗位信息
        self.current_job_name = None
        self.current_job_knowledge = {}
        self.current_evaluation_standard = None
        # 招聘要求
        self.employer_requirements = []
        self.requirement_status = []
        self.current_requirement_index = None
        self.current_follow_up_count = 0
        self.max_follow_ups = 2
        # 专业能力评价
        self.completed_competencies = []
        self.competency_evaluations = []
        # 面试历史
        self.interview_history = []
        self.candidate_analysis = {}
        # 数据库完整题库、当前面试题目计划及题目状态
        # _professional_question_bank：当前岗位从 Neo4j 读取的全部题目
        # _professional_questions：本场面试按题型配额抽取后的题目（默认 10 道）
        self._professional_question_bank = []
        self._professional_questions = []
        self._professional_question_index = 0
        self._current_professional_question = None
        self._professional_question_limit = 10
        # 简历与选题状态：用于简历个性化、考核点覆盖和防止语义重复
        self.resume_text = ""
        self._asked_question_keys = set()
        self._asked_question_texts = []
        self._asked_competency_keys = set()
        self._last_question_meta = {}
        # 招聘条件核验只占面试前段少量轮次，避免十轮面试都耗在同一类条件上
        self._requirement_questions_used = 0
        self._max_requirement_questions = 2
        # 当前招聘要求阶段的问题
        self._current_requirement_question = ""
    # =========================================================
    # 基础工具
    # =========================================================
    def close(self):
        try:
            self.neo4j.close()
        except Exception:
            pass
    def _chat(
        self,
        messages,
        temperature=0.2
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature
        )
        return (
            response.choices[0].message.content or ""
        ).strip()
    @staticmethod
    def _parse_json(
        text: str,
        default=None
    ):
        if default is None:
            default = {}
        if not text:
            return default
        cleaned = re.sub(
            r"^\s*```(?:json)?\s*",
            "",
            text,
            flags=re.IGNORECASE
        )
        cleaned = re.sub(
            r"\s*```\s*$",
            "",
            cleaned
        )
        try:
            return json.loads(cleaned)
        except Exception:
            pass
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(
                    cleaned[start:end + 1]
                )
            except Exception:
                pass
        return default
    def _safe_chat_json(
        self,
        messages,
        default=None
    ):
        if default is None:
            default = {}
        try:
            result = self._chat(messages)
            parsed = self._parse_json(
                result,
                default=default
            )
            return parsed
        except Exception as exc:
            print(
                f"[Agent] Qwen JSON 调用失败：{exc}"
            )
            return default
    @staticmethod
    def _as_float(
        value,
        default=0.0
    ) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default
    # =========================================================
    # 一、岗位识别
    # =========================================================
    def identify_job(
        self,
        employer_requirement: str
    ) -> str:
        job_names = self.neo4j.get_job_names()
        if not job_names:
            raise RuntimeError(
                "Neo4j 中没有找到 Job 岗位节点，"
                "请检查 housekeeping 数据库"
            )
        prompt = f"""
你是家政招聘岗位识别助手。
请根据招聘需求，从指定岗位中选出最匹配的一个。
只能从岗位列表中选择，不得自行创造岗位名称。
招聘需求：
{employer_requirement}
岗位列表：
{json.dumps(job_names, ensure_ascii=False)}
只输出 JSON：
{{"job_name": "岗位名称"}}
"""
        result = self._safe_chat_json(
            [
                {
                    "role": "system",
                    "content": (
                        "你是严谨的家政岗位识别助手，"
                        "只能从给定列表选择岗位。"
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            default={}
        )
        chosen = result.get("job_name")
        if chosen not in job_names:
            # 模型返回异常时，先尝试关键词匹配。
            chosen = next(
                (
                    job
                    for job in job_names
                    if job in (employer_requirement or "")
                ),
                job_names[0]
            )
        self.current_job_name = chosen
        self._asked_question_keys = set()
        self._asked_question_texts = []
        self._asked_competency_keys = set()
        self._last_question_meta = {}
        self._requirement_questions_used = 0
        self.resume_text = ""
        self.interview_history = []
        self.competency_evaluations = []
        self.completed_competencies = []
        self.current_job_knowledge = (
            self.neo4j.get_job_knowledge(chosen)
            or {
                "job_name": chosen,
                "tasks": [],
                "skills": [],
                "experiences": [],
                "certificates": [],
                "assessment_points": []
            }
        )
        self.current_evaluation_standard = (
            self.neo4j.get_job_evaluation_standard(chosen)
        )
        # 从 Neo4j 加载该岗位的完整题库，再按题型比例生成本场面试计划。
        self._professional_question_bank = (
            self.neo4j.get_job_questions(chosen) or []
        )
        self._professional_question_index = 0
        self._current_professional_question = None
        self._prepare_professional_question_plan()
        print(f"[Agent] 当前岗位：{self.current_job_name}")
        print(
            f"[Agent] 数据库完整题库数量："
            f"{len(self._professional_question_bank)}"
        )
        print(
            f"[Agent] 本场专业题目计划数量："
            f"{len(self._professional_questions)}"
        )
        print(
            "[Agent] 本场题型分布：",
            self._get_question_type_counts(self._professional_questions)
        )
        return chosen
    # =========================================================
    # 二、提取招聘要求
    # =========================================================
    def extract_employer_requirements(
        self,
        employer_requirement: str
    ):
        prompt = f"""
请从下面的家政招聘需求中提取需要核验的条件。
分类 type 只能为：
experience、skill、certificate、
work_condition、work_object、other。
每条要求必须包含：
- type：条件类别
- requirement：具体条件
- hard：是否为硬性条件，true 或 false
- status：初始状态，固定为 unverified
- evidence：初始为空字符串
- confidence：初始为 0
不要把原文没有提到的条件添加进去。
招聘需求：
{employer_requirement}
只输出 JSON：
{{
  "requirements": [
    {{
      "type": "skill",
      "requirement": "具体技能要求",
      "hard": false,
      "status": "unverified",
      "evidence": "",
      "confidence": 0
    }}
  ]
}}
"""
        result = self._safe_chat_json(
            [
                {
                    "role": "system",
                    "content": (
                        "你是家政招聘信息抽取助手。"
                        "只抽取文本中真实存在的要求。"
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            default={}
        )
        requirements = result.get(
            "requirements",
            []
        )
        if not isinstance(requirements, list):
            requirements = []
        cleaned = []
        for item in requirements:
            if not isinstance(item, dict):
                continue
            text = str(
                item.get("requirement", "")
            ).strip()
            if not text:
                continue
            status = item.get(
                "status",
                "unverified"
            )
            if status not in (
                "met",
                "unmet",
                "unverified"
            ):
                status = "unverified"
            cleaned.append({
                "type": str(
                    item.get("type", "other")
                ),
                "requirement": text,
                "hard": bool(
                    item.get("hard", False)
                ),
                "status": status,
                "evidence": str(
                    item.get("evidence", "")
                ),
                "confidence": self._as_float(
                    item.get("confidence", 0),
                    0
                )
            })
        # 如果模型没有抽取出要求，避免状态机卡住。
        if not cleaned and (
            employer_requirement or ""
        ).strip():
            cleaned.append({
                "type": "other",
                "requirement": (
                    "确认候选人是否符合本岗位的主要招聘要求"
                ),
                "hard": False,
                "status": "unverified",
                "evidence": "",
                "confidence": 0
            })
        self.employer_requirements = cleaned
        self.requirement_status = cleaned
        self.current_requirement_index = None
        self.current_follow_up_count = 0
        return cleaned
    # =========================================================
    # 三、简历分析
    # =========================================================
    def analyze_candidate(
        self,
        employer_requirement: str,
        resume: str,
        structured_resume: Optional[dict] = None,
    ):
        if not self.current_job_name:
            self.identify_job(
                employer_requirement
            )
        self.resume_text = str(resume or "").strip()
        if not self.employer_requirements:
            self.extract_employer_requirements(
                employer_requirement
            )
        structured_resume = structured_resume if isinstance(structured_resume, dict) else {}
        # 明确证书/经历来自简历自述，不能因为写在结构化字段中就当成已核验事实。
        structured_json = json.dumps(structured_resume, ensure_ascii=False, default=str)[:12000]
        prompt = f"""
请根据候选人简历文本及结构化字段，评估每条招聘要求是否得到简历证据支持。
status 只能是：
met、unmet、unverified。
规则：
1. 简历明确支持该要求，才可以判定 met。
2. 简历明确表明不满足，才可以判定 unmet。
3. 简历没有提及或证据不足，应判定 unverified。
4. 不要编造简历内容。
招聘要求：
{json.dumps(self.employer_requirements, ensure_ascii=False)}
候选人简历原文（候选人自述，尚未独立核验）：
{resume}
结构化简历字段（同样属于简历解析结果，不是独立核验结果）：
{structured_json}
特别规则：
- 证书字段只表示“简历声明持有”，不能标记为已核验；应继续通过面试追问或后台证书图片检查核实。
- 结构化字段与原文冲突时，不要自行选择一个当成事实，应保持 unverified 并指出冲突。
- 不要把简历未提及的技能、经历或证书补充为事实。
只输出 JSON：
{{
  "requirements": [
    {{
      "requirement": "原招聘要求",
      "status": "unverified",
      "evidence": "简历依据",
      "confidence": 0.5
    }}
  ]
}}
"""
        result = self._safe_chat_json(
            [
                {
                    "role": "system",
                    "content": (
                        "你是谨慎的简历评估助手，"
                        "必须以简历证据为依据。"
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            default={}
        )
        assessed = result.get(
            "requirements",
            []
        )
        by_text = {}
        if isinstance(assessed, list):
            for item in assessed:
                if isinstance(item, dict):
                    key = str(
                        item.get("requirement", "")
                    ).strip()
                    if key:
                        by_text[key] = item
        for item in self.employer_requirements:
            candidate = by_text.get(
                item["requirement"],
                {}
            )
            status = candidate.get(
                "status",
                "unverified"
            )
            if status not in (
                "met",
                "unmet",
                "unverified"
            ):
                status = "unverified"
            item["status"] = status
            item["evidence"] = str(
                candidate.get("evidence", "") or ""
            )
            item["confidence"] = self._as_float(
                candidate.get("confidence", 0),
                0
            )
        self.requirement_status = (
            self.employer_requirements
        )
        self.candidate_analysis = {
            "job_name": self.current_job_name,
            "resume": resume,
            "requirements": self.employer_requirements
        }
        return self.candidate_analysis
    # =========================================================
    # 四、招聘要求问题
    # =========================================================
    def _get_next_requirement_index(self):
        # 第一优先级：尚未核验的硬性要求。
        for i, item in enumerate(
            self.employer_requirements
        ):
            if (
                item.get("hard")
                and item.get("status") == "unverified"
            ):
                return i
        # 第二优先级：尚未核验的其他要求。
        for i, item in enumerate(
            self.employer_requirements
        ):
            if item.get("status") == "unverified":
                return i
        return None
    def all_hard_requirements_resolved(self):
        return all(
            item.get("status") != "unverified"
            for item in self.employer_requirements
            if item.get("hard")
        )
    def generate_first_question(self) -> str:
        """开始招聘条件核验；最多占用少量轮次，随后进入岗位能力题。"""
        self._requirement_questions_used = 0
        index = self._get_next_requirement_index()
        if index is None or self._max_requirement_questions <= 0:
            self.current_requirement_index = None
            return ""
        self.current_requirement_index = index
        self.current_follow_up_count = 0
        self._requirement_questions_used += 1
        question = self._generate_question_for_requirement(
            self.employer_requirements[index]
        )
        self._remember_question(question, phase="requirement")
        return question

    def _generate_question_for_requirement(
        self,
        requirement: Dict[str, Any]
    ) -> str:
        prompt = f"""
你是专业的家政岗位面试官。
请围绕下面的招聘条件，提出一个简短、自然、适合口语面试的问题。
一次只问一个问题，不要解释，不要给出答案。
岗位：{self.current_job_name}
条件类别：{requirement.get("type")}
待核验条件：{requirement.get("requirement")}
只返回问题本身。
"""
        try:
            question = self._chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "你是简洁、专业、友善的家政面试官。"
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.35
            ).strip().strip('"“”')
        except Exception as exc:
            print(
                f"[Agent] 招聘要求问题生成失败：{exc}"
            )
            question = ""
        if not question or len(question) > 180:
            question = (
                f"请您具体介绍一下，您在"
                f"“{requirement.get('requirement')}”"
                f"方面的实际情况或经验？"
            )
        self._current_requirement_question = question
        return question
    # =========================================================
    # 五、分析招聘要求阶段的回答
    # =========================================================
    def analyze_answer(
        self,
        question: str,
        answer: str
    ) -> Dict[str, Any]:
        index = self.current_requirement_index
        if (
            index is None
            or index >= len(self.employer_requirements)
        ):
            result = {
                "status": "unverified",
                "evidence": answer,
                "confidence": 0.3,
                "comment": "当前没有可核验的招聘条件。"
            }
            self.interview_history.append({
                "phase": "requirement",
                "question": question,
                "answer": answer,
                "analysis": result
            })
            return result
        requirement = self.employer_requirements[index]
        prompt = f"""
你是家政招聘面试评估员。
判断候选人回答是否能证明其满足招聘条件。
status 只能为：
- met：回答有明确证据支持满足条件
- unmet：回答明确表明不满足条件
- unverified：回答含糊、没有证据或无法判断
不要因为候选人只说“可以”“没问题”就判定 met。
岗位：{self.current_job_name}
招聘条件：{requirement.get("requirement")}
条件类别：{requirement.get("type")}
面试问题：{question}
候选人回答：{answer}
只输出 JSON：
{{
  "status": "unverified",
  "evidence": "回答中体现的依据",
  "confidence": 0.5,
  "comment": "简短说明"
}}
"""
        result = self._safe_chat_json(
            [
                {
                    "role": "system",
                    "content": (
                        "请依据候选人实际回答判断，"
                        "不得编造证据。"
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            default={}
        )
        status = result.get(
            "status",
            "unverified"
        )
        if status not in (
            "met",
            "unmet",
            "unverified"
        ):
            status = "unverified"
        analysis = {
            "status": status,
            "evidence": str(
                result.get("evidence", answer)
            ),
            "confidence": self._as_float(
                result.get("confidence", 0.4),
                0.4
            ),
            "comment": str(
                result.get("comment", "")
            )
        }
        requirement["status"] = status
        requirement["evidence"] = analysis["evidence"]
        requirement["confidence"] = analysis["confidence"]
        self.requirement_status = (
            self.employer_requirements
        )
        self.interview_history.append({
            "phase": "requirement",
            "question": question,
            "answer": answer,
            "requirement": requirement.get("requirement"),
            "analysis": analysis
        })
        return analysis
    # =========================================================
    # 六、招聘要求追问及阶段切换
    # =========================================================
    def generate_next_question(
        self,
        analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """推进招聘条件核验；达到上限后进入专业面试，防止重复盘问单一条件。"""
        index = self.current_requirement_index
        if index is None or index >= len(self.employer_requirements):
            return {
                "action": "professional" if self._professional_questions else "end",
                "question": ""
            }

        current = self.employer_requirements[index]
        status = (analysis or {}).get("status", current.get("status", "unverified"))

        # 仅允许一次澄清追问，并且不能突破招聘条件阶段的轮次上限。
        if (
            status == "unverified"
            and self.current_follow_up_count < 1
            and self._requirement_questions_used < self._max_requirement_questions
        ):
            self.current_follow_up_count += 1
            self._requirement_questions_used += 1
            followup = self._generate_follow_up_question(current)
            if followup and not self._is_duplicate_question(followup):
                self._remember_question(followup, phase="requirement")
                return {"action": "follow_up", "question": followup}

        # 在有限轮次内，优先核验下一条尚未核验的条件；否则转专业题。
        next_index = None
        if self._requirement_questions_used < self._max_requirement_questions:
            for i, item in enumerate(self.employer_requirements):
                if i != index and item.get("status") == "unverified" and item.get("hard"):
                    next_index = i
                    break
            if next_index is None:
                for i, item in enumerate(self.employer_requirements):
                    if i != index and item.get("status") == "unverified":
                        next_index = i
                        break

        if next_index is not None:
            self.current_requirement_index = next_index
            self.current_follow_up_count = 0
            self._requirement_questions_used += 1
            question = self._generate_question_for_requirement(self.employer_requirements[next_index])
            if self._is_duplicate_question(question):
                # 若模型生成重复问题，使用确定性的条件核验问法。
                question = f"关于“{self.employer_requirements[next_index].get('requirement', '')}”，您能介绍一下实际情况吗？"
            self._remember_question(question, phase="requirement")
            return {"action": "next_requirement", "question": question}

        self.current_requirement_index = None
        return {
            "action": "professional" if self._professional_questions else "end",
            "question": ""
        }

    def _generate_follow_up_question(
        self,
        requirement: Dict[str, Any]
    ) -> str:
        prompt = f"""
你是家政面试官。
候选人的回答还不足以核实招聘条件，请提出一个简短的澄清问题。
不要重复上一题，不要一次提出多个问题。
岗位：{self.current_job_name}
招聘条件：{requirement.get("requirement")}
上一问题：{self._current_requirement_question}
只返回一个问题。
"""
        try:
            question = self._chat(
                [
                    {
                        "role": "system",
                        "content": "你是简洁、礼貌的家政面试官。"
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.35
            ).strip().strip('"“”')
        except Exception as exc:
            print(
                f"[Agent] 追问生成失败：{exc}"
            )
            question = ""
        if not question or len(question) > 180:
            question = (
                f"您能再具体说明一下，"
                f"您在“{requirement.get('requirement')}”"
                f"方面的实际经历吗？"
            )
        self._current_requirement_question = question
        return question
    # =========================================================
    # 专业题型配额：为每场面试生成不重复的 10 题计划
    # =========================================================
    @staticmethod
    def _get_question_type_counts(questions):
        """统计题型分布，便于日志检查。"""
        counts = {}
        for item in questions or []:
            question_type = item.get("question_type") or "专业能力"
            counts[question_type] = counts.get(question_type, 0) + 1
        return counts
    @staticmethod
    def _normalize_question(text: str) -> str:
        text = str(text or "").lower().strip()
        text = re.sub(r"[\s，。！？、；：,.!?;:（）()【】\[\]{}“”\"'‘’]+", "", text)
        for prefix in ("请问", "请您", "您能否", "您是否", "如果", "假如", "请介绍一下"):
            if text.startswith(prefix):
                text = text[len(prefix):]
        return text

    @classmethod
    def _question_tokens(cls, text: str):
        """轻量级中文问题关键词，用于拦截明显的同义重复题。"""
        normalized = cls._normalize_question(text)
        stop = set("请问您能否是否如何怎样怎么如果假如遇到发生时候什么哪些一下具体介绍说明一下吗呢的了和与以及进行处理工作经验情况" )
        return {ch for ch in normalized if ch not in stop and not ch.isspace()}

    def _is_duplicate_question(self, question: str, threshold: float = 0.62) -> bool:
        normalized = self._normalize_question(question)
        if not normalized:
            return True
        for old in self._asked_question_texts:
            old_normalized = self._normalize_question(old)
            if normalized == old_normalized or normalized in old_normalized or old_normalized in normalized:
                return True
            a = self._question_tokens(normalized)
            b = self._question_tokens(old_normalized)
            if a and b:
                similarity = len(a & b) / max(1, len(a | b))
                if similarity >= threshold:
                    return True
        return False

    def _remember_question(self, question: str, phase: str = "professional"):
        question = str(question or "").strip()
        if question:
            self._asked_question_texts.append(question)
            self._asked_question_keys.add(self._normalize_question(question))
            self._last_question_meta = {"question": question, "phase": phase}

    def _prepare_professional_question_plan(self):
        """以考核点覆盖和题目差异为优先，不再按固定题型比例随机抽题。"""
        bank = list(self._professional_question_bank or [])
        unique_bank = []
        seen = set()
        for raw in bank:
            if not isinstance(raw, dict):
                continue
            question = str(raw.get("question") or "").strip()
            normalized = self._normalize_question(question)
            if not question or not normalized or normalized in seen:
                continue
            # 过滤数据库中明显语义重复的题目；同一考核点且措辞高度相似也视为重复。
            raw_points = set(raw.get("assessment_points") or [])
            raw_skills = set(raw.get("skills") or [])
            duplicate = False
            for old_item in unique_bank:
                similarity = self._similar_question_text(question, old_item.get("question", ""))
                old_points = set(old_item.get("assessment_points") or [])
                old_skills = set(old_item.get("skills") or [])
                same_assessment = bool(raw_points and old_points and raw_points == old_points)
                same_skill = bool(raw_skills and old_skills and raw_skills == old_skills)
                if similarity >= 0.72 or ((same_assessment or same_skill) and similarity >= 0.28):
                    duplicate = True
                    break
            if duplicate:
                continue
            seen.add(normalized)
            item = dict(raw)
            item["question"] = question
            item["question_type"] = str(item.get("question_type") or "专业能力").strip()
            item["skills"] = item.get("skills") or []
            item["assessment_points"] = item.get("assessment_points") or []
            item["answer_points"] = item.get("answer_points") or []
            unique_bank.append(item)

        if not unique_bank:
            self._professional_questions = []
            self._professional_question_index = 0
            self._current_professional_question = None
            return

        selected = []
        selected_norms = set()
        covered = set()
        type_counts = {}
        remaining = list(unique_bank)
        while remaining and len(selected) < self._professional_question_limit:
            best_item = None
            best_score = float("-inf")
            for item in remaining:
                q = item["question"]
                if self._is_duplicate_question(q) or self._normalize_question(q) in selected_norms:
                    continue
                competencies = set(item.get("assessment_points", [])) | set(item.get("skills", []))
                new_coverage = len(competencies - covered)
                qtype = item.get("question_type", "专业能力")
                # 优先覆盖新考核点；其次避免同题型连续堆积；再适度优先安全题。
                score = new_coverage * 5.0 - type_counts.get(qtype, 0) * 1.8
                if any(k in q for k in ("安全", "跌倒", "噎食", "窒息", "烫伤", "急救", "突发")):
                    score += 1.2
                if item.get("answer_points"):
                    score += 0.3
                # 对题目顺序加入微小确定性扰动，不再完全随机抽取。
                score -= unique_bank.index(item) * 0.0001
                if score > best_score:
                    best_score, best_item = score, item
            if best_item is None:
                break
            selected.append(best_item)
            selected_norms.add(self._normalize_question(best_item["question"]))
            covered.update(best_item.get("assessment_points", []))
            covered.update(best_item.get("skills", []))
            qtype = best_item.get("question_type", "专业能力")
            type_counts[qtype] = type_counts.get(qtype, 0) + 1
            remaining.remove(best_item)

        self._professional_questions = selected
        self._professional_question_index = 0
        self._current_professional_question = None
        print("[Agent] 已生成覆盖优先的专业题计划：", len(selected))
        print("[Agent] 计划题型分布：", self._get_question_type_counts(selected))
        print("[Agent] 计划覆盖考核点：", sorted(covered))

    @classmethod
    def _similar_question_text(cls, first: str, second: str) -> float:
        a = cls._question_tokens(first)
        b = cls._question_tokens(second)
        if not a or not b:
            return 1.0 if cls._normalize_question(first) == cls._normalize_question(second) else 0.0
        return len(a & b) / max(1, len(a | b))

    # =========================================================
    # 七、专业能力阶段：从 Neo4j 题库取题
    # =========================================================
    def _personalize_professional_question(self, item: Dict[str, Any]) -> str:
        """在不改变知识图谱考核目标的前提下，结合简历改写成个性化口语问题。"""
        base_question = str(item.get("question") or "").strip()
        resume = str(self.resume_text or "").strip()
        if not resume:
            return base_question

        # 简历只取前 6000 字，避免把过长简历塞入每次模型请求。
        resume_excerpt = resume[:6000]
        history = self._asked_question_texts[-8:]
        prompt = f"""
你是智慧家政 AI 面试官。请把数据库中的标准题目改写成一条适合当前候选人的个性化面试问题。
要求：
1. 必须保留原题的核心考核目标、技能和安全要求，不得改变考核方向。
2. 只有当简历中存在明确相关经历时，才可以引用该经历；不能虚构简历事实。
3. 如果简历没有相关经历，仍然提出原题或自然的情景题，不要强行提及简历。
4. 不得重复历史问题，也不要把多个问题拼成一个问题。
5. 只输出一句简洁、自然的中文问题，不要解释，不要输出引号或 JSON。
岗位：{self.current_job_name}
标准题目：{base_question}
题目类型：{item.get('question_type', '专业能力')}
关联技能：{json.dumps(item.get('skills', []), ensure_ascii=False)}
关联考核点：{json.dumps(item.get('assessment_points', []), ensure_ascii=False)}
候选人简历：
{resume_excerpt}
本场已问问题：
{json.dumps(history, ensure_ascii=False)}
"""
        try:
            personalized = self._chat(
                [
                    {"role": "system", "content": "只生成一个与标准考核目标一致的个性化面试问题。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.25,
            ).strip().strip('"“”')
        except Exception as exc:
            print(f"[Agent] 简历个性化改写失败，回退标准题：{exc}")
            personalized = ""

        if not personalized or len(personalized) > 160 or self._is_duplicate_question(personalized):
            return base_question
        return personalized

    def generate_professional_question(self) -> Optional[str]:
        """按考核点覆盖选择下一题，并结合简历个性化表达；同场禁止重复提问。"""
        if not self.current_job_name:
            return None
        if not self._professional_question_bank:
            self._professional_question_bank = self.neo4j.get_job_questions(self.current_job_name) or []
            self._prepare_professional_question_plan()
        if not self._professional_questions and self._professional_question_bank:
            self._prepare_professional_question_plan()

        while self._professional_question_index < len(self._professional_questions):
            item = self._professional_questions[self._professional_question_index]
            self._professional_question_index += 1
            asked_question = self._personalize_professional_question(item)
            if self._is_duplicate_question(asked_question):
                asked_question = item.get("question", "").strip()
            if self._is_duplicate_question(asked_question):
                print("[Agent] 跳过重复问题：", asked_question)
                continue

            current = dict(item)
            current["asked_question"] = asked_question
            self._current_professional_question = current
            self._remember_question(asked_question, phase="professional")
            print(
                f"[Agent] 专业题目 {self._professional_question_index}/"
                f"{len(self._professional_questions)}"
            )
            print("[Agent] 实际问题：", asked_question)
            print("[Agent] 标准题目：", item.get("question"))
            print("[Agent] 考核点：", item.get("assessment_points", []))
            return asked_question

        self._current_professional_question = None
        return None

    # =========================================================
    # 八、使用题库答案要点评价专业回答
    # =========================================================
    def analyze_professional_answer(
        self,
        question: str,
        answer: str
    ) -> Dict[str, Any]:
        item = self._current_professional_question
        # 防止调用顺序变化导致拿错题目。
        if (
            not item
            or (item.get("question", "").strip() != (question or "").strip()
                and item.get("asked_question", "").strip() != (question or "").strip())
        ):
            item = self.neo4j.get_question_by_text(
                self.current_job_name or "",
                question
            )
        if not item:
            item = {
                "question": question,
                "question_type": "专业能力",
                "difficulty": "中",
                "answer_points": [],
                "skills": [],
                "assessment_points": [],
                "followup": ""
            }
        answer_points = item.get(
            "answer_points",
            []
        ) or []
        skills = item.get(
            "skills",
            []
        ) or []
        assessment_points = item.get(
            "assessment_points",
            []
        ) or []
        evaluation_standard = self.current_evaluation_standard or {}
        evaluation_dimensions = evaluation_standard.get("dimensions", [])
        source_question = str(item.get("question") or "").strip()
        evaluation_criteria = [
            criterion
            for dimension in evaluation_dimensions
            for criterion in dimension.get("criteria", [])
            if str(criterion.get("source_question") or "").strip() == source_question
        ]
        criterion_prompt_data = [
            {
                "criterion_id": criterion.get("criterion_id"),
                "criterion": criterion.get("name"),
                "dimension": dimension.get("name"),
                "assessment_point": criterion.get("assessment_point"),
                "source_question": criterion.get("source_question"),
                "dimension_weight": dimension.get("weight"),
                "criterion_weight": criterion.get("weight"),
                "assessment_point_aliases": criterion.get("assessment_point_aliases", []),
                "key_points": [
                    {
                        "point_id": point.get("point_id"),
                        "text": point.get("text"),
                        "weight": point.get("weight"),
                        "required": point.get("required", True),
                        "safety_critical": point.get("safety_critical", False),
                    }
                    for point in criterion.get("key_points", [])
                ],
                "rubric_levels": criterion.get("rubric_levels", []),
            }
            for dimension in evaluation_dimensions
            for criterion in dimension.get("criteria", [])
            if str(criterion.get("source_question") or "").strip() == source_question
        ]
        competency = (
            assessment_points[0]
            if assessment_points
            else (
                skills[0]
                if skills
                else item.get(
                    "question_type",
                    "专业能力"
                )
            )
        )
        prompt = f"""
你是专业的家政人员能力评估员。
请依据数据库中的题目、标准答案要点和关联考核点，
评价候选人回答的专业程度。
评分范围：0-100%，所有分数均表示百分比。
评分原则：
1. 以标准答案要点为主要评价依据。
2. 只评价候选人实际表达出的内容，不得臆测其掌握了未提及的技能。
3. 如果涉及老人护理、婴幼儿照护、用药、跌倒、
   噎食或其他安全问题，重点评价风险识别和规范处置。
4. 如果回答存在明显安全隐患，应在评分和评语中体现。
5. 不要因为回答很长就直接给高分。
6. 标准答案要点为空时，可以结合岗位常识评价，
   但不能编造数据库中的标准答案。
7. 仅评估与本题直接相关的图谱标准；未涉及的标准标记为 not_assessed，不能因为未提及就推断为候选人能力缺失。
8. 图谱关键点只有在候选人回答中有明确依据时才能标记命中；安全关键点错误时必须在评语中指出。
岗位：{self.current_job_name}
题目类型：
{item.get("question_type", "专业能力")}
难度：
{item.get("difficulty", "中")}
面试问题：
{question}
候选人回答：
{answer}
关联技能：
{json.dumps(skills, ensure_ascii=False)}
关联考核点：
{json.dumps(assessment_points, ensure_ascii=False)}
标准答案要点：
{json.dumps(answer_points, ensure_ascii=False)}
评估标准图谱（如为空，按题目标准答案要点评价）：
{json.dumps(criterion_prompt_data, ensure_ascii=False)}
请只输出 JSON：
{{
  "score": 70,
  "evidence": "候选人回答中体现的证据",
  "comment": "回答的优点、不足和安全性评价",
  "covered_points": ["已覆盖的标准答案要点"],
  "missing_points": ["未覆盖的标准答案要点"],
  "criteria_evaluations": [
    {{"criterion_id": "图谱中的标准ID", "status": "assessed", "score": 70,
     "matched_point_ids": ["命中的key point ID"],
     "missing_point_ids": ["未命中的key point ID"],
     "evidence": "对应候选人原话或回答事实"}}
  ]
}}
"""
        result = self._safe_chat_json(
            [
                {
                    "role": "system",
                    "content": (
                        "你是严谨的家政专业能力评估员。"
                        "评分必须依据题库标准答案要点，"
                        "优先关注安全、规范和风险处置。"
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            default={}
        )
        score = self._as_float(
            result.get("score", 0),
            0
        )
        score = max(
            0.0,
            min(100.0, score)
        )
        covered_points = result.get(
            "covered_points",
            []
        )
        missing_points = result.get(
            "missing_points",
            []
        )
        if not isinstance(covered_points, list):
            covered_points = []
        if not isinstance(missing_points, list):
            missing_points = []
        raw_criterion_evaluations = result.get("criteria_evaluations", [])
        if not isinstance(raw_criterion_evaluations, list):
            raw_criterion_evaluations = []
        known_criterion_ids = {
            criterion.get("criterion_id")
            for criterion in evaluation_criteria
            if criterion.get("criterion_id")
        }
        criterion_points_by_id = {
            criterion.get("criterion_id"): {
                point.get("point_id")
                for point in criterion.get("key_points", [])
                if isinstance(point, dict) and point.get("point_id")
            }
            for criterion in evaluation_criteria
            if criterion.get("criterion_id")
        }
        criterion_evaluations = []
        for criterion_result in raw_criterion_evaluations:
            if not isinstance(criterion_result, dict):
                continue
            criterion_id = criterion_result.get("criterion_id")
            if known_criterion_ids and criterion_id not in known_criterion_ids:
                continue
            status = criterion_result.get("status", "assessed")
            if status not in ("assessed", "not_assessed", "unverified"):
                status = "unverified"
            criterion_score = self._as_float(criterion_result.get("score"), -1)
            if criterion_score < 0 or status != "assessed":
                criterion_score = None
            else:
                criterion_score = round(max(0.0, min(100.0, criterion_score)), 1)
            matched = criterion_result.get("matched_point_ids", [])
            missing = criterion_result.get("missing_point_ids", [])
            valid_point_ids = criterion_points_by_id.get(criterion_id, set())
            matched = set(matched) & valid_point_ids if isinstance(matched, list) else set()
            missing = set(missing) & valid_point_ids if isinstance(missing, list) else set()
            missing -= matched
            criterion_evaluations.append({
                "criterion_id": criterion_id,
                "status": status,
                "score": criterion_score,
                "matched_point_ids": sorted(matched),
                "missing_point_ids": sorted(missing),
                "evidence": str(criterion_result.get("evidence", "")),
            })
        analysis = {
            "competency": competency,
            "score": round(score, 1),
            "evidence": str(
                result.get("evidence", answer)
            ),
            "comment": str(
                result.get(
                    "comment",
                    "未能生成详细评价。"
                )
            ),
            "covered_points": covered_points,
            "missing_points": missing_points,
            "criteria_evaluations": criterion_evaluations,
            "question": question,
            "difficulty": item.get(
                "difficulty",
                "中"
            ),
            "skills": skills,
            "assessment_points": assessment_points,
            "answer_points": answer_points
        }
        self.competency_evaluations.append(
            analysis
        )
        self.completed_competencies.append(
            competency
        )
        self.interview_history.append({
            "phase": "professional",
            "question": question,
            "answer": answer,
            "analysis": analysis
        })
        print(
            f"[Agent] 专业能力评分：{score}"
        )
        return analysis
    # =========================================================
    # 九、生成最终面试评价
    # =========================================================

    def generate_final_evaluation(
        self,
        resume_evidence: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """输出原始结构化面试资料；百分比及推荐结论统一由 InterviewEvaluator 计算。"""
        requirements = [
            dict(item)
            for item in (self.employer_requirements or [])
            if isinstance(item, dict)
        ]
        competencies = [
            dict(item)
            for item in (self.competency_evaluations or [])
            if isinstance(item, dict)
        ]
        resume_evidence = resume_evidence if isinstance(resume_evidence, dict) else {}
        evidence_for_summary = {
            "certificates": resume_evidence.get("certificates", []),
            "images": [
                {
                    key: item.get(key)
                    for key in (
                        "category", "description", "certificate_title",
                        "issuing_organization", "validity_text", "certificate_text",
                        "visible_items", "uncertainties", "verification_status",
                    )
                    if item.get(key) is not None
                }
                for item in resume_evidence.get("images", [])
                if isinstance(item, dict)
            ],
        }

        summary_prompt = f"""
请根据以下结构化面试记录，写一段客观、简洁的中文综合摘要，约 2-4 句话。
只总结有证据支持的表现和仍需核实的事项；不要计算或编造百分比、权重、推荐等级。
招聘要求核验：
{json.dumps(requirements, ensure_ascii=False, default=str)}
专业能力逐题记录：
{json.dumps(competencies, ensure_ascii=False, default=str)}
简历证书和图片识别线索（可能未完成核验）：
{json.dumps(evidence_for_summary, ensure_ascii=False, default=str)}
请把图片描述和简历证书只作为待核验线索；不得据此声称证书真实有效或候选人已具备相关能力。
"""
        try:
            summary = self._chat(
                [
                    {
                        "role": "system",
                        "content": "你是谨慎、客观的家政招聘面试记录整理员。",
                    },
                    {"role": "user", "content": summary_prompt},
                ],
                temperature=0.2,
            )
        except Exception as exc:
            print(f"[Agent] 最终摘要生成失败：{exc}")
            summary = "面试结构化记录已生成；请结合下方逐项核验和逐题评价查看候选人表现。"

        return {
            "job_name": self.current_job_name,
            "summary": summary,
            "requirements": requirements,
            "requirement_details": requirements,
            "requirement_status": requirements,
            "competency_evaluations": competencies,
            "competency_details": competencies,
            "resume_evidence": resume_evidence or {"certificates": [], "images": []},
            "evaluation_standard": self.current_evaluation_standard,
            "interview_history": self.interview_history or [],
            "question_bank_count": len(self._professional_question_bank),
            "professional_question_plan_count": len(self._professional_questions),
            "professional_questions_used": len(competencies),
        }
