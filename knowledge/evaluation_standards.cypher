// Run after the base graph and neo4j新增.txt question expansion have been loaded.
// Neo4j 5+. Idempotent: this script does not delete Job, Question, Skill,
// AssessmentPoint, or legacy EvaluationStandard nodes.

CREATE CONSTRAINT evaluation_standard_id_unique IF NOT EXISTS
FOR (n:EvaluationStandard) REQUIRE n.standard_id IS UNIQUE;
CREATE CONSTRAINT evaluation_dimension_id_unique IF NOT EXISTS
FOR (n:EvaluationDimension) REQUIRE n.dimension_id IS UNIQUE;
CREATE CONSTRAINT evaluation_criterion_id_unique IF NOT EXISTS
FOR (n:EvaluationCriterion) REQUIRE n.criterion_id IS UNIQUE;
CREATE CONSTRAINT evaluation_key_point_id_unique IF NOT EXISTS
FOR (n:EvaluationKeyPoint) REQUIRE n.point_id IS UNIQUE;
CREATE CONSTRAINT evaluation_rubric_id_unique IF NOT EXISTS
FOR (n:EvaluationRubricLevel) REQUIRE n.rubric_id IS UNIQUE;

// Retire and unlink the earlier one-size-fits-all standard, if it exists.
MATCH (:Job)-[oldLink:USES_EVALUATION_STANDARD]->
      (oldStandard:EvaluationStandard {standard_id: "homecare_core_v1"})
DELETE oldLink
WITH DISTINCT oldStandard
SET oldStandard.status = "retired";

// Each job gets an independent standard and role-adjusted top-level weights.
WITH [
  {
    job: "育儿嫂", code: "NANNY", standard_id: "nanny_care_v1",
    standard_name: "育儿嫂岗位面试评估标准", category: "婴幼儿照护",
    dimensions: [
      {id: "professional_skill", name: "专业技能掌握", weight: 0.28, sort: 1},
      {id: "safety_risk", name: "安全规范与风险识别", weight: 0.25, sort: 2},
      {id: "emergency_response", name: "应急处理能力", weight: 0.20, sort: 3},
      {id: "service_communication", name: "服务沟通能力", weight: 0.15, sort: 4},
      {id: "situational_judgment", name: "情景判断与经验核实", weight: 0.12, sort: 5}
    ]
  },
  {
    job: "家政保姆", code: "HOUSEKEEPER", standard_id: "housekeeper_home_v1",
    standard_name: "家政保姆岗位面试评估标准", category: "家庭服务",
    dimensions: [
      {id: "professional_skill", name: "清洁烹饪与家务技能", weight: 0.35, sort: 1},
      {id: "safety_risk", name: "家庭安全与卫生规范", weight: 0.20, sort: 2},
      {id: "emergency_response", name: "突发情况处理能力", weight: 0.15, sort: 3},
      {id: "service_communication", name: "服务沟通与家庭边界", weight: 0.15, sort: 4},
      {id: "situational_judgment", name: "事务安排与经验核实", weight: 0.15, sort: 5}
    ]
  },
  {
    job: "老人护理员", code: "ELDERCARE", standard_id: "elder_care_v1",
    standard_name: "老人护理员岗位面试评估标准", category: "老人照护",
    dimensions: [
      {id: "professional_skill", name: "老人日常照护技能", weight: 0.25, sort: 1},
      {id: "safety_risk", name: "老人安全与风险识别", weight: 0.25, sort: 2},
      {id: "emergency_response", name: "应急判断与处置能力", weight: 0.25, sort: 3},
      {id: "service_communication", name: "尊重沟通与陪伴", weight: 0.15, sort: 4},
      {id: "situational_judgment", name: "情景判断与照护边界", weight: 0.10, sort: 5}
    ]
  }
] AS configs
UNWIND configs AS config
MATCH (job:Job {name: config.job})
MERGE (standard:EvaluationStandard {standard_id: config.standard_id})
SET standard.name = config.standard_name,
    standard.version = 1,
    standard.status = "active",
    standard.scope = "job_specific",
    standard.job_name = config.job,
    standard.job_category = config.category,
    standard.description = "由岗位题库、考察点及标准答案要点构建；各岗位独立评分，首版权重待业务样本校准。",
    standard.weights_status = "initial_not_calibrated",
    standard.score_min = 0,
    standard.score_max = 100
MERGE (job)-[:USES_EVALUATION_STANDARD]->(standard)
WITH config, standard
UNWIND config.dimensions AS dimensionRow
MERGE (dimension:EvaluationDimension {
  dimension_id: config.code + "::" + dimensionRow.id
})
SET dimension.name = dimensionRow.name,
    dimension.weight = dimensionRow.weight,
    dimension.sort_order = dimensionRow.sort,
    dimension.job_name = config.job,
    dimension.description = "岗位专属维度权重；无已评估题目时不按零分处理。"
MERGE (standard)-[:HAS_DIMENSION]->(dimension);

// Create one assessment criterion per actual job question. The question's own
// answer_points become weighted key points, so a question is never scored
// against another role's standards or against unrelated questions.
WITH [
  {job: "育儿嫂", code: "NANNY", standard_id: "nanny_care_v1"},
  {job: "家政保姆", code: "HOUSEKEEPER", standard_id: "housekeeper_home_v1"},
  {job: "老人护理员", code: "ELDERCARE", standard_id: "elder_care_v1"}
] AS configs
UNWIND configs AS config
MATCH (job:Job {name: config.job})-[:HAS_QUESTION]->(question:InterviewQuestion)
OPTIONAL MATCH (question)-[:ASSESSES]->(assessment:AssessmentPoint)
OPTIONAL MATCH (question)-[:TESTS_SKILL]->(skill:Skill)
WITH config, job, question, assessment, skill,
     coalesce(assessment.name, "") AS assessmentName,
     coalesce(question.question_type, "") AS questionType,
     coalesce(question.answer_points, []) AS answerPoints
WITH config, job, question, assessment, skill, assessmentName, questionType, answerPoints,
     CASE
       WHEN assessmentName CONTAINS "突发"
         OR questionType CONTAINS "紧急"
         OR questionType CONTAINS "应急"
         THEN "emergency_response"
       WHEN assessmentName CONTAINS "安全"
         OR assessmentName CONTAINS "卫生"
         OR questionType CONTAINS "安全"
         OR any(point IN answerPoints WHERE
           point CONTAINS "风险" OR point CONTAINS "污染" OR point CONTAINS "消毒")
         THEN "safety_risk"
       WHEN assessmentName CONTAINS "沟通"
         OR assessmentName CONTAINS "服务"
         OR questionType CONTAINS "沟通"
         THEN "service_communication"
       WHEN assessmentName CONTAINS "真实"
         OR assessmentName CONTAINS "经验"
         OR assessmentName CONTAINS "安排"
         OR assessmentName CONTAINS "责任"
         OR assessmentName CONTAINS "隐私"
         OR questionType CONTAINS "经验核实"
         OR questionType CONTAINS "职业素养"
         THEN "situational_judgment"
       ELSE "professional_skill"
     END AS dimensionKey
MATCH (standard:EvaluationStandard {standard_id: config.standard_id})
MATCH (standard)-[:HAS_DIMENSION]->
      (dimension:EvaluationDimension {dimension_id: config.code + "::" + dimensionKey})
WITH config, job, question, assessment, skill, assessmentName, answerPoints, dimension
WITH config, job, question, assessment, skill, assessmentName, answerPoints, dimension,
     config.code + "::" + question.question AS criterionId
MERGE (criterion:EvaluationCriterion {criterion_id: criterionId})
SET criterion.name = CASE WHEN assessmentName = "" THEN "岗位专业题" ELSE assessmentName END,
    criterion.assessment_point = assessmentName,
    criterion.source_question = question.question,
    criterion.question_type = question.question_type,
    criterion.job_name = config.job,
    criterion.weight = 1.0,
    criterion.score_min = 0,
    criterion.score_max = 100,
    criterion.pass_threshold = 60,
    criterion.scoring_method = "weighted_answer_point_match",
    criterion.version = 1
MERGE (dimension)-[:HAS_CRITERION]->(criterion)
MERGE (criterion)-[:EVALUATES_QUESTION]->(question)
FOREACH (_ IN CASE WHEN assessment IS NULL THEN [] ELSE [1] END |
  MERGE (criterion)-[:BASED_ON_ASSESSMENT]->(assessment)
  MERGE (assessment)-[:MAPS_TO]->(criterion)
)
FOREACH (_ IN CASE WHEN skill IS NULL THEN [] ELSE [1] END |
  MERGE (criterion)-[:BASED_ON_SKILL]->(skill)
)
WITH config, criterion, question,
     CASE WHEN size(answerPoints) = 0
       THEN ["结合本题岗位要求说明判断依据、处理步骤和后续观察"]
       ELSE answerPoints
     END AS pointTexts
UNWIND range(0, size(pointTexts) - 1) AS pointIndex
WITH config, criterion, question, pointTexts, pointIndex,
     pointTexts[pointIndex] AS pointText
MERGE (point:EvaluationKeyPoint {
  point_id: criterion.criterion_id + "::P" + toString(pointIndex + 1)
})
SET point.text = pointText,
    point.weight = 1.0 / size(pointTexts),
    point.required = true,
    point.safety_critical = any(term IN [
      "安全", "风险", "急救", "停止", "医疗", "卫生", "消毒",
      "过敏", "跌倒", "呼吸", "窒息", "药物", "污染", "求助"
    ] WHERE pointText CONTAINS term),
    point.version = 1
MERGE (criterion)-[:HAS_KEY_POINT]->(point);

// Attach the same four percentage-based interpretation bands to every
// question-level criterion in these three role standards.
MATCH (standard:EvaluationStandard)
WHERE standard.standard_id IN ["nanny_care_v1", "housekeeper_home_v1", "elder_care_v1"]
MATCH (standard)-[:HAS_DIMENSION]->(:EvaluationDimension)
      -[:HAS_CRITERION]->(criterion:EvaluationCriterion)
WITH DISTINCT criterion
UNWIND [
  {id: "weak", name: "待加强", min: 0, max: 59.99, description: "关键答案要点缺失、操作不完整或存在重要风险；需人工重点复核。"},
  {id: "developing", name: "部分达到", min: 60, max: 74.99, description: "覆盖部分关键要点，仍缺少步骤、证据或后续处理。"},
  {id: "competent", name: "达到要求", min: 75, max: 89.99, description: "主要关键要点覆盖，操作基本正确并结合岗位情境说明。"},
  {id: "strong", name: "表现扎实", min: 90, max: 100, description: "关键要点完整、准确、条理清晰，能说明风险控制与复核。"}
] AS levelRow
WITH criterion, levelRow, criterion.criterion_id + "::" + levelRow.id AS rubricId
MERGE (level:EvaluationRubricLevel {rubric_id: rubricId})
SET level.name = levelRow.name,
    level.score_min = levelRow.min,
    level.score_max = levelRow.max,
    level.description = levelRow.description,
    level.version = 1
MERGE (criterion)-[:HAS_RUBRIC_LEVEL]->(level);

// Sanity check: each configured role should have an active standard, dimensions,
// and question criteria. This returns counts; it does not alter the graph.
MATCH (job:Job)-[:USES_EVALUATION_STANDARD]->(standard:EvaluationStandard {status: "active"})
WHERE job.name IN ["育儿嫂", "家政保姆", "老人护理员"]
OPTIONAL MATCH (standard)-[:HAS_DIMENSION]->(dimension:EvaluationDimension)
OPTIONAL MATCH (dimension)-[:HAS_CRITERION]->(criterion:EvaluationCriterion)
RETURN job.name AS 岗位,
       standard.standard_id AS 评估标准,
       count(DISTINCT dimension) AS 评估维度数,
       count(DISTINCT criterion) AS 题目评估项数
ORDER BY 岗位;
