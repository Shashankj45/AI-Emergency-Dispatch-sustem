"""Structured emergency information assessment (non-diagnostic decision support)."""

from src.assessment.emergency_assessor import (
    ASSESSMENT_CATEGORIES,
    CONSCIOUSNESS_OPTIONS,
    BREATHING_OPTIONS,
    INJURY_OPTIONS,
    AFFECTED_COUNT_OPTIONS,
    REPORTED_SEVERITY_OPTIONS,
    EmergencyAssessment,
    assess_emergency,
    map_category_to_emergency_type,
)

__all__ = [
    "AFFECTED_COUNT_OPTIONS",
    "ASSESSMENT_CATEGORIES",
    "BREATHING_OPTIONS",
    "CONSCIOUSNESS_OPTIONS",
    "EmergencyAssessment",
    "INJURY_OPTIONS",
    "REPORTED_SEVERITY_OPTIONS",
    "assess_emergency",
    "map_category_to_emergency_type",
]
