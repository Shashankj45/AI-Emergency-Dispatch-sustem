"""Transparent rule-based emergency information & triage categorization module.

SAFETY NOTICE:
- This module is an emergency information structuring & dispatch-support utility ONLY.
- It does NOT diagnose diseases or medical conditions.
- It does NOT recommend medical treatments or medications.
- It NEVER delays ambulance dispatch when fields are incomplete or 'Unknown'.
- Language models are NOT permitted to override these transparent rules or clinical control.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional

from src.utils.validators import VALID_ASSESSMENT_CATEGORIES, ValidationError, sanitize_text_field, validate_choice

ASSESSMENT_CATEGORIES = (
    "Road accident",
    "Cardiac emergency",
    "Stroke symptoms",
    "Breathing difficulty",
    "Severe bleeding",
    "Burns",
    "Unconsciousness",
    "Other medical emergency",
)

CONSCIOUSNESS_OPTIONS = ("Alert", "Drowsy / Confused", "Unresponsive", "Unknown")
BREATHING_OPTIONS = ("Normal / None", "Mild / Moderate Difficulty", "Severe Difficulty / Not Breathing", "Unknown")
INJURY_OPTIONS = ("None Reported", "Minor Cuts / Bruises", "Fracture / Blunt Trauma", "Severe Bleeding", "Burns", "Unknown")
AFFECTED_COUNT_OPTIONS = ("1", "2", "3+", "Unknown")
REPORTED_SEVERITY_OPTIONS = ("Critical", "High", "Moderate", "Unknown")

CATEGORY_TO_ENGINE_TYPE = {
    "Road accident": "Trauma/RTA",
    "Cardiac emergency": "Cardiac",
    "Stroke symptoms": "Stroke",
    "Breathing difficulty": "Respiratory",
    "Severe bleeding": "Trauma/RTA",
    "Burns": "Burn",
    "Unconsciousness": "General Medical",
    "Other medical emergency": "General Medical",
}

REQUIRED_CAPABILITIES_BY_CATEGORY = {
    "Road accident": ["Trauma care", "Emergency department services", "Surgical facilities"],
    "Cardiac emergency": ["Cardiac care", "Emergency department services", "ICU facilities"],
    "Stroke symptoms": ["Stroke care", "Neurological services", "Emergency department services"],
    "Breathing difficulty": ["Emergency department services", "ICU / respiratory support"],
    "Severe bleeding": ["Trauma care", "Emergency department services", "Surgical facilities"],
    "Burns": ["Burn & trauma care", "Emergency department services", "ICU facilities"],
    "Unconsciousness": ["Emergency department services", "ICU / stabilization", "Neurological care"],
    "Other medical emergency": ["Emergency department services", "General stabilization"],
}

ASSESSMENT_SAFETY_DISCLAIMER = (
    "Decision-support categorization only: does NOT diagnose diseases, recommend treatments, "
    "or replace emergency physicians. Incomplete or 'Unknown' fields never delay ambulance dispatch."
)


@dataclass(frozen=True)
class EmergencyAssessment:
    """Structured emergency report with transparent categorization rules."""

    emergency_category: str
    mapped_emergency_type: str
    priority: int  # 1=Time-Critical, 2=Urgent, 3=Standard
    urgency_tier: str
    is_time_critical: bool
    dispatch_ready: bool
    reported_symptoms: List[str]
    consciousness_status: str
    breathing_difficulty: str
    visible_injuries: str
    affected_people: str
    reported_severity: str
    required_hospital_services: List[str]
    triggered_rules: List[str]
    missing_or_unknown_fields: List[str] = field(default_factory=list)
    disclaimer: str = ASSESSMENT_SAFETY_DISCLAIMER


def map_category_to_emergency_type(category_or_type: str) -> str:
    """Map either an assessment category or internal emergency type to the core engine emergency type."""
    text = str(category_or_type or "").strip()
    if text in CATEGORY_TO_ENGINE_TYPE:
        return CATEGORY_TO_ENGINE_TYPE[text]
    return text


def assess_emergency(
    emergency_category: str,
    reported_symptoms: Optional[Iterable[str]] = None,
    consciousness_status: str = "Unknown",
    breathing_difficulty: str = "Unknown",
    visible_injuries: str = "Unknown",
    affected_people: str = "Unknown",
    reported_severity: str = "Unknown",
    notes: str = "",
) -> EmergencyAssessment:
    """Structure incoming emergency info using transparent rules without delaying dispatch."""
    cat = validate_choice(emergency_category, VALID_ASSESSMENT_CATEGORIES, "Emergency category")
    cons = validate_choice(consciousness_status or "Unknown", CONSCIOUSNESS_OPTIONS, "Consciousness status")
    breath = validate_choice(breathing_difficulty or "Unknown", BREATHING_OPTIONS, "Breathing difficulty")
    injuries = validate_choice(visible_injuries or "Unknown", INJURY_OPTIONS, "Visible injuries")
    affected = validate_choice(affected_people or "Unknown", AFFECTED_COUNT_OPTIONS, "Affected people")
    sev = validate_choice(reported_severity or "Unknown", REPORTED_SEVERITY_OPTIONS, "Reported severity")

    clean_symptoms = [
        sanitize_text_field(s, "Symptom", max_length=80)
        for s in (reported_symptoms or [])
        if str(s).strip()
    ]
    _ = sanitize_text_field(notes, "Notes", max_length=240)

    missing_fields: List[str] = []
    for fname, fval in (
        ("consciousness_status", cons),
        ("breathing_difficulty", breath),
        ("visible_injuries", injuries),
        ("affected_people", affected),
        ("reported_severity", sev),
    ):
        if fval == "Unknown":
            missing_fields.append(fname)

    rules: List[str] = []
    priority = 3

    # Transparent rule-based urgency assignment (no medical diagnosis)
    if cat in {"Cardiac emergency", "Stroke symptoms", "Unconsciousness"}:
        priority = 1
        rules.append(f"Rule R1: Category '{cat}' is flagged potentially time-critical (Priority 1).")

    if cons == "Unresponsive":
        priority = 1
        rules.append("Rule R2: Unresponsive consciousness status elevates to Priority 1.")
    elif cons == "Drowsy / Confused" and priority > 2:
        priority = 2
        rules.append("Rule R2b: Altered consciousness elevates to at least Priority 2.")

    if breath == "Severe Difficulty / Not Breathing":
        priority = 1
        rules.append("Rule R3: Severe breathing difficulty elevates to Priority 1.")
    elif breath == "Mild / Moderate Difficulty" and priority > 2:
        priority = 2
        rules.append("Rule R3b: Reported breathing difficulty elevates to at least Priority 2.")

    if injuries in {"Severe Bleeding", "Burns"} or cat == "Severe bleeding":
        priority = 1 if sev == "Critical" or cat == "Severe bleeding" else min(priority, 2)
        rules.append(f"Rule R4: Reported '{injuries}' / '{cat}' requires rapid emergency dispatch (Priority {priority}).")

    if affected == "3+":
        priority = 1
        rules.append("Rule R5: Multiple affected individuals (3+) elevates dispatch to Priority 1.")

    if sev == "Critical":
        priority = 1
        rules.append("Rule R6: Caller-reported severity 'Critical' sets Priority 1.")
    elif sev == "High" and priority > 2:
        priority = 2
        rules.append("Rule R6b: Caller-reported severity 'High' sets Priority 2.")

    if cat in {"Road accident", "Breathing difficulty", "Burns"} and priority > 2:
        priority = 2
        rules.append(f"Rule R7: Category '{cat}' defaults to minimum Priority 2 (Urgent).")

    if not rules:
        rules.append(f"Rule R8: Standard urgency (Priority {priority}) for '{cat}'; dispatch proceeds without delay.")

    if missing_fields:
        rules.append(
            f"Safety Policy S1: Missing/Unknown fields ({', '.join(missing_fields)}) logged — dispatch NOT delayed."
        )

    tier_map = {
        1: "Time-Critical (Priority 1)",
        2: "Urgent (Priority 2)",
        3: "Standard (Priority 3)",
    }
    return EmergencyAssessment(
        emergency_category=cat,
        mapped_emergency_type=CATEGORY_TO_ENGINE_TYPE[cat],
        priority=priority,
        urgency_tier=tier_map[priority],
        is_time_critical=(priority == 1),
        dispatch_ready=True,
        reported_symptoms=clean_symptoms,
        consciousness_status=cons,
        breathing_difficulty=breath,
        visible_injuries=injuries,
        affected_people=affected,
        reported_severity=sev,
        required_hospital_services=list(REQUIRED_CAPABILITIES_BY_CATEGORY[cat]),
        triggered_rules=rules,
        missing_or_unknown_fields=missing_fields,
        disclaimer=ASSESSMENT_SAFETY_DISCLAIMER,
    )
