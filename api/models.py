from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from api.database import Base


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    patient_id: Mapped[str] = mapped_column(
        String(100),
        unique=True,
        nullable=False,
        index=True,
    )

    age: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    gender: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    education: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    race: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    ethnicity: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    marital_status: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )

    analyses: Mapped[list["Analysis"]] = relationship(
        back_populates="patient",
        cascade="all, delete-orphan",
    )


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    patient_db_id: Mapped[int] = mapped_column(
        ForeignKey("patients.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    analysis_status: Mapped[str] = mapped_column(
        String(50),
        default="COMPLETED",
        nullable=False,
    )

    mri_filename: Mapped[str | None] = mapped_column(
        String(500),
        nullable=True,
    )

    clinical_note: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    clinical_input: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
    )

    risk_input: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
    )

    final_diagnosis: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
        index=True,
    )

    final_confidence: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    decision_policy: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    requires_review: Mapped[bool | None] = mapped_column(
        Boolean,
        nullable=True,
    )

    mri_prediction: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    mri_confidence: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    clinical_prediction: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    clinical_confidence: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    full_report: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
    )

    patient: Mapped["Patient"] = relationship(
        back_populates="analyses",
    )