"""Future-ready domain entities preparing Phase 2 persistence (users, patients, cases, reports)."""

from .domain import (
    CaseStatus,
    ClinicalCaseRecord,
    DiagnosticReportRecord,
    ModalitySubmissionRecord,
    PatientRecord,
    UserRecord,
    UserRole,
)

__all__ = [
    "UserRole",
    "CaseStatus",
    "UserRecord",
    "PatientRecord",
    "ModalitySubmissionRecord",
    "ClinicalCaseRecord",
    "DiagnosticReportRecord",
]
