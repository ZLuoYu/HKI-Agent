import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()


class Neo4jClient:
    """智慧家政 AI 面试官的 Neo4j 知识图谱访问类。"""

    def __init__(self):
        self.uri = os.getenv("NEO4J_URI")
        self.username = os.getenv("NEO4J_USERNAME")
        self.password = os.getenv("NEO4J_PASSWORD")
        self.database = os.getenv(
            "NEO4J_DATABASE", "housekeeping"
        )

        if not self.uri:
            raise ValueError("没有读取到 NEO4J_URI，请检查 .env")
        if not self.username:
            raise ValueError("没有读取到 NEO4J_USERNAME，请检查 .env")
        if not self.password:
            raise ValueError("没有读取到 NEO4J_PASSWORD，请检查 .env")

        self.driver = GraphDatabase.driver(
            self.uri,
            auth=(self.username, self.password)
        )

    def close(self):
        if getattr(self, "driver", None):
            self.driver.close()

    def test_connection(self) -> str:
        with self.driver.session(
            database=self.database
        ) as session:
            record = session.run(
                "RETURN 'Neo4j 连接成功！' AS message"
            ).single()

            return record["message"]

    # =========================================================
    # 查询所有岗位
    # =========================================================

    def get_job_names(self) -> List[str]:
        query = """
        MATCH (j:Job)
        RETURN DISTINCT j.name AS job_name
        ORDER BY job_name
        """

        with self.driver.session(
            database=self.database
        ) as session:
            return [
                record["job_name"]
                for record in session.run(query)
                if record["job_name"]
            ]

    # =========================================================
    # 查询岗位所需技能
    # =========================================================

    def get_job_skills(
        self,
        job_name: str
    ) -> List[str]:

        query = """
        MATCH (j:Job {name: $job_name})
              -[:REQUIRES_SKILL]->
              (s:Skill)
        RETURN DISTINCT s.name AS skill
        ORDER BY skill
        """

        with self.driver.session(
            database=self.database
        ) as session:
            return [
                record["skill"]
                for record in session.run(
                    query,
                    job_name=job_name
                )
                if record["skill"]
            ]

    # =========================================================
    # 查询岗位任务、技能、经验、证书和考核点
    # =========================================================

    def get_job_knowledge(
        self,
        job_name: str
    ) -> Optional[Dict[str, Any]]:

        queries = {
            "tasks": """
                MATCH (j:Job {name: $job_name})
                      -[:INCLUDES_TASK]->(n:Task)
                RETURN DISTINCT n.name AS name
                ORDER BY name
            """,

            "skills": """
                MATCH (j:Job {name: $job_name})
                      -[:REQUIRES_SKILL]->(n:Skill)
                RETURN DISTINCT n.name AS name
                ORDER BY name
            """,

            "experiences": """
                MATCH (j:Job {name: $job_name})
                      -[:REQUIRES_EXPERIENCE]->(n:Experience)
                RETURN DISTINCT n.name AS name
                ORDER BY name
            """,

            "certificates": """
                MATCH (j:Job {name: $job_name})
                      -[:REQUIRES_CERTIFICATE]->(n:Certificate)
                RETURN DISTINCT n.name AS name
                ORDER BY name
            """,

            "assessment_points": """
                MATCH (j:Job {name: $job_name})
                      -[:REQUIRES_SKILL]->(:Skill)
                      -[:ASSESSED_BY]->(a:AssessmentPoint)
                RETURN DISTINCT a.name AS name
                ORDER BY name
            """
        }

        with self.driver.session(
            database=self.database
        ) as session:

            job_record = session.run(
                """
                MATCH (j:Job {name: $job_name})
                RETURN j.name AS name
                """,
                job_name=job_name
            ).single()

            if not job_record:
                return None

            data = {
                "job_name": job_record["name"]
            }

            for key, query in queries.items():
                data[key] = [
                    record["name"]
                    for record in session.run(
                        query,
                        job_name=job_name
                    )
                    if record["name"]
                ]

            # 如果技能没有连接考核点，则从题目关联中补充。
            if not data["assessment_points"]:
                fallback_query = """
                MATCH (:Job {name: $job_name})
                      -[:HAS_QUESTION]->
                      (:InterviewQuestion)
                      -[:ASSESSES]->
                      (a:AssessmentPoint)
                RETURN DISTINCT a.name AS name
                ORDER BY name
                """

                data["assessment_points"] = [
                    record["name"]
                    for record in session.run(
                        fallback_query,
                        job_name=job_name
                    )
                    if record["name"]
                ]

            return data

    def get_job_evaluation_standard(
        self,
        job_name: str,
    ) -> Optional[Dict[str, Any]]:
        """Load the active, versioned evaluation rubric linked to a job."""
        with self.driver.session(database=self.database) as session:
            standard_record = session.run(
                """
                MATCH (:Job {name: $job_name})-[:USES_EVALUATION_STANDARD]->
                      (standard:EvaluationStandard {status: 'active'})
                RETURN properties(standard) AS standard,
                       standard.version AS version
                ORDER BY version DESC
                LIMIT 1
                """,
                job_name=job_name,
            ).single()
            if not standard_record:
                return None

            standard = dict(standard_record["standard"] or {})
            standard_id = standard.get("standard_id")
            if not standard_id:
                return None

            dimension_rows = session.run(
                """
                MATCH (:EvaluationStandard {standard_id: $standard_id})
                      -[:HAS_DIMENSION]->(dimension:EvaluationDimension)
                RETURN properties(dimension) AS dimension
                ORDER BY dimension.sort_order, dimension.name
                """,
                standard_id=standard_id,
            )
            dimensions = [dict(row["dimension"] or {}) for row in dimension_rows]

            criterion_rows = session.run(
                """
                MATCH (:EvaluationStandard {standard_id: $standard_id})
                      -[:HAS_DIMENSION]->(dimension:EvaluationDimension)
                      -[:HAS_CRITERION]->(criterion:EvaluationCriterion)
                OPTIONAL MATCH (criterion)-[:HAS_KEY_POINT]->(point:EvaluationKeyPoint)
                RETURN dimension.dimension_id AS dimension_id,
                       criterion.name AS criterion_name,
                       properties(criterion) AS criterion,
                       collect(DISTINCT properties(point)) AS key_points
                ORDER BY dimension_id, criterion_name
                """,
                standard_id=standard_id,
            )
            criteria_by_dimension: dict[str, list[dict[str, Any]]] = {}
            criterion_ids: list[str] = []
            for row in criterion_rows:
                criterion = dict(row["criterion"] or {})
                criterion_id = criterion.get("criterion_id")
                if not criterion_id:
                    continue
                criterion["key_points"] = [
                    dict(point)
                    for point in (row["key_points"] or [])
                    if point
                ]
                criterion["rubric_levels"] = []
                criteria_by_dimension.setdefault(row["dimension_id"], []).append(criterion)
                criterion_ids.append(criterion_id)

            if criterion_ids:
                rubric_rows = session.run(
                    """
                    MATCH (criterion:EvaluationCriterion)-[:HAS_RUBRIC_LEVEL]->
                          (rubric:EvaluationRubricLevel)
                    WHERE criterion.criterion_id IN $criterion_ids
                    RETURN criterion.criterion_id AS criterion_id,
                           collect(DISTINCT properties(rubric)) AS rubric_levels
                    """,
                    criterion_ids=criterion_ids,
                )
                rubrics_by_criterion = {
                    row["criterion_id"]: [
                        dict(level)
                        for level in (row["rubric_levels"] or [])
                        if level
                    ]
                    for row in rubric_rows
                }
                for criteria in criteria_by_dimension.values():
                    for criterion in criteria:
                        criterion["rubric_levels"] = rubrics_by_criterion.get(
                            criterion["criterion_id"], []
                        )

            for dimension in dimensions:
                dimension["criteria"] = criteria_by_dimension.get(
                    dimension.get("dimension_id"), []
                )

            return {
                "standard": standard,
                "dimensions": dimensions,
            }

    # =========================================================
    # 核心新增：查询岗位完整面试题库
    # =========================================================

    
    def get_job_questions(
        self,
        job_name: str,
        question_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        查询指定岗位的面试题。

        question_type 不传时，返回该岗位全部题目；
        传入时，只返回指定题型的题目。
        """

        query = """
        MATCH (j:Job {name: $job_name})
              -[:HAS_QUESTION]->
              (q:InterviewQuestion)

        WHERE $question_type IS NULL
           OR q.question_type = $question_type

        OPTIONAL MATCH (q)-[:TESTS_SKILL]->(s:Skill)
        OPTIONAL MATCH (q)-[:ASSESSES]->(a:AssessmentPoint)

        RETURN
            q.question AS question,
            coalesce(q.question_type, '专业能力')
                AS question_type,
            coalesce(q.difficulty, '中')
                AS difficulty,
            coalesce(q.answer_points, [])
                AS answer_points,
            coalesce(q.followup, '')
                AS followup,
            collect(DISTINCT s.name) AS skills,
            collect(DISTINCT a.name) AS assessment_points

        ORDER BY question
        """

        with self.driver.session(
            database=self.database
        ) as session:

            records = session.run(
                query,
                job_name=job_name,
                question_type=question_type
            )

            questions = []

            for record in records:
                question = record["question"]

                if not question:
                    continue

                questions.append({
                    "question": question,
                    "question_type": (
                        record["question_type"] or "专业能力"
                    ),
                    "difficulty": (
                        record["difficulty"] or "中"
                    ),
                    "answer_points": list(
                        record["answer_points"] or []
                    ),
                    "followup": record["followup"] or "",
                    "skills": list(
                        record["skills"] or []
                    ),
                    "assessment_points": list(
                        record["assessment_points"] or []
                    ),
                    "job_name": job_name
                })

            return questions


    # =========================================================
    # 根据题目文本查询单道题
    # =========================================================

    def get_question_by_text(
        self,
        job_name: str,
        question: str
    ) -> Optional[Dict[str, Any]]:

        if not job_name or not question:
            return None

        for item in self.get_job_questions(job_name):
            if (
                item["question"].strip()
                == question.strip()
            ):
                return item

        return None
