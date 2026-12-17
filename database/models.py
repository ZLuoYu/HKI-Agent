from datetime import datetime

from sqlalchemy import (
    Column,
    Integer,
    String,
    Text,
    DateTime,
    ForeignKey,
    UniqueConstraint,
    Index,
    Numeric,
)
from sqlalchemy.dialects.mysql import JSON
from sqlalchemy.orm import relationship

from database.connection import Base


class Employer(Base):
    """雇主信息。"""

    __tablename__ = "employers"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    contact_name = Column(String(100), nullable=True)
    contact_phone = Column(String(30), nullable=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False)

    job_requirements = relationship(
        "JobRequirement",
        back_populates="employer",
    )


class Candidate(Base):
    """候选人基本信息。"""

    __tablename__ = "candidates"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    phone = Column(String(30), nullable=True, index=True)
    email = Column(String(150), nullable=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    updated_at = Column(
        DateTime,
        default=datetime.now,
        onupdate=datetime.now,
        nullable=False,
    )

    resumes = relationship(
        "Resume",
        back_populates="candidate",
    )
    interviews = relationship(
        "Interview",
        back_populates="candidate",
    )


class JobRequirement(Base):
    """岗位招聘要求，支持保存不同版本。"""

    __tablename__ = "job_requirements"

    id = Column(Integer, primary_key=True, index=True)

    employer_id = Column(
        Integer,
        ForeignKey("employers.id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
    )

    job_name = Column(String(100), nullable=False, index=True)
    job_code = Column(String(100), nullable=False)
    version = Column(Integer, nullable=False, default=1)

    requirement_text = Column(Text, nullable=True)
    requirement_data = Column(JSON, nullable=True)

    created_at = Column(DateTime, default=datetime.now, nullable=False)

    employer = relationship(
        "Employer",
        back_populates="job_requirements",
    )
    interviews = relationship(
        "Interview",
        back_populates="job_requirement",
    )

    __table_args__ = (
        UniqueConstraint(
            "job_code",
            "version",
            name="uq_job_code_version",
        ),
    )


class Resume(Base):
    """候选人简历及解析结果。"""

    __tablename__ = "resumes"

    id = Column(Integer, primary_key=True, index=True)

    candidate_id = Column(
        Integer,
        ForeignKey("candidates.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    file_name = Column(String(255), nullable=True)
    file_path = Column(String(500), nullable=True)

    parsed_text = Column(Text, nullable=True)
    parsed_data = Column(JSON, nullable=True)

    created_at = Column(DateTime, default=datetime.now, nullable=False)

    candidate = relationship(
        "Candidate",
        back_populates="resumes",
    )
    interviews = relationship(
        "Interview",
        back_populates="resume",
    )


class Interview(Base):
    """一场独立的面试。"""

    __tablename__ = "interviews"

    id = Column(Integer, primary_key=True, index=True)

    session_id = Column(
        String(64),
        unique=True,
        nullable=False,
        index=True,
    )

    candidate_id = Column(
        Integer,
        ForeignKey("candidates.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    job_requirement_id = Column(
        Integer,
        ForeignKey("job_requirements.id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
    )

    resume_id = Column(
        Integer,
        ForeignKey("resumes.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    status = Column(String(30), nullable=False, default="created")
    started_at = Column(DateTime, nullable=True)
    ended_at = Column(DateTime, nullable=True)

    metadata_json = Column(JSON, nullable=True)

    created_at = Column(DateTime, default=datetime.now, nullable=False)

    candidate = relationship(
        "Candidate",
        back_populates="interviews",
    )
    job_requirement = relationship(
        "JobRequirement",
        back_populates="interviews",
    )
    resume = relationship(
        "Resume",
        back_populates="interviews",
    )
    answers = relationship(
        "InterviewAnswer",
        back_populates="interview",
        cascade="all, delete-orphan",
        order_by="InterviewAnswer.question_order",
    )
    evaluation = relationship(
        "InterviewEvaluation",
        back_populates="interview",
        uselist=False,
        cascade="all, delete-orphan",
    )


class InterviewAnswer(Base):
    """每道面试题及候选人的回答。"""

    __tablename__ = "interview_answers"

    id = Column(Integer, primary_key=True, index=True)

    interview_id = Column(
        Integer,
        ForeignKey("interviews.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    question_order = Column(Integer, nullable=False)
    question_text = Column(Text, nullable=False)
    question_type = Column(String(50), nullable=True)

    answer_text = Column(Text, nullable=True)

    asked_at = Column(DateTime, nullable=True)
    answered_at = Column(DateTime, nullable=True)
    response_duration_seconds = Column(Integer, nullable=True)

    score = Column(JSON, nullable=True)

    created_at = Column(DateTime, default=datetime.now, nullable=False)

    interview = relationship(
        "Interview",
        back_populates="answers",
    )

    __table_args__ = (
        UniqueConstraint(
            "interview_id",
            "question_order",
            name="uq_interview_question_order",
        ),
        Index(
            "ix_answer_interview_order",
            "interview_id",
            "question_order",
        ),
    )


class InterviewEvaluation(Base):
    """一场面试的最终评估报告。"""

    __tablename__ = "interview_evaluations"

    id = Column(Integer, primary_key=True, index=True)

    interview_id = Column(
        Integer,
        ForeignKey("interviews.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )

    # =====================================================
    # 原有评分字段，继续保留兼容
    # =====================================================

    final_score = Column(Integer, nullable=True)
    requirement_score = Column(Integer, nullable=True)
    professional_score = Column(Integer, nullable=True)
    hard_requirement_score = Column(Integer, nullable=True)

    # =====================================================
    # 新增：百分比评估字段
    # 数值范围 0-100，保留两位小数
    # =====================================================

    overall_match_percent = Column(
        Numeric(5, 2),
        nullable=True,
    )

    requirement_match_percent = Column(
        Numeric(5, 2),
        nullable=True,
    )

    hard_requirement_percent = Column(
        Numeric(5, 2),
        nullable=True,
    )

    professional_match_percent = Column(
        Numeric(5, 2),
        nullable=True,
    )

    # =====================================================
    # 新增：结构化评估明细
    # =====================================================

    dimension_scores = Column(
        JSON,
        nullable=True,
    )

    requirement_details = Column(
        JSON,
        nullable=True,
    )

    competency_details = Column(
        JSON,
        nullable=True,
    )

    # =====================================================
    # 原有评估信息
    # =====================================================

    recommendation = Column(String(100), nullable=True)
    interview_conclusion = Column(Text, nullable=True)

    strengths = Column(JSON, nullable=True)
    risks = Column(JSON, nullable=True)

    # 保存完整评估报告，方便历史报告回看
    report_json = Column(JSON, nullable=True)

    evaluator_version = Column(String(100), nullable=True)

    created_at = Column(
        DateTime,
        default=datetime.now,
        nullable=False,
    )

    updated_at = Column(
        DateTime,
        default=datetime.now,
        onupdate=datetime.now,
        nullable=False,
    )

    interview = relationship(
        "Interview",
        back_populates="evaluation",
    )