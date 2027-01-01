"""OpenCKP v0.1 interchange models."""

import json
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class KnowledgeLevel(StrEnum):
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    L4 = "L4"
    L5 = "L5"


class KnowledgeType(StrEnum):
    RECOMMENDATION = "recommendation"
    DIAGNOSTIC_CRITERIA = "criteria"
    MEDICATION_RULE = "medication_rule"
    MECHANISM_CONCEPT = "concept"
    CASE_REFERENCE = "case_reference"
    PATIENT_FAQ = "patient_faq"


class AuthorityTier(StrEnum):
    HOSPITAL_PROTOCOL = "hospital_protocol"
    NATIONAL_GUIDELINE = "national_guideline"
    INTERNATIONAL_GUIDELINE = "intl_guideline"
    EXPERT_CONSENSUS = "expert_consensus"
    TEXTBOOK_DRUG_LABEL = "textbook_drug_label"
    UNVERIFIED_WEB = "unverified_web"


class EntryStatus(StrEnum):
    DRAFT = "draft"
    AUTO_VALIDATED = "auto_validated"
    FIRST_REVIEWED = "first_reviewed"
    DUAL_REVIEWED = "dual_reviewed"
    PUBLISHED = "published"
    REJECTED = "rejected"
    DEPRECATED = "deprecated"


class PregnancyStage(StrEnum):
    PRECONCEPTION = "preconception"
    TRIMESTER_1 = "trimester_1"
    TRIMESTER_2 = "trimester_2"
    TRIMESTER_3 = "trimester_3"
    INTRAPARTUM = "intrapartum"
    POSTPARTUM = "postpartum"
    ALL_PREGNANCY = "all_pregnancy"


EntryId = Annotated[str, Field(pattern=r"^CKP-[A-Z0-9]+-[A-Z0-9]+-[0-9]{4}$")]
SemVer = Annotated[str, Field(pattern=r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Nonempty = Annotated[str, Field(min_length=1)]
Week = Annotated[float, Field(ge=0, le=45)]
Audience = Literal["clinician", "patient"]
Scalar = float | str | bool
Operator = Literal["<", "<=", ">", ">=", "==", "!=", "in", "present"]
Predicate = Literal["HAS_SYMPTOM", "DIAGNOSED_BY", "TREATED_BY", "CONTRAINDICATES",
                    "REQUIRES_MONITORING", "ESCALATES_TO"]


class SourceAnchor(Model):
    doc_file: Nonempty
    section_path: Nonempty
    page: Annotated[int, Field(ge=1)] | None
    span_start: Annotated[int, Field(ge=0)] | None
    span_end: Annotated[int, Field(ge=0)] | None
    verbatim_quote: str
    quote_sha256: Digest
    modality: Literal["text", "table", "image_vlm", "page_vlm"] = "text"
    image_sha256: Digest | None = None


class SourceMetadata(Model):
    source_id: Nonempty
    title: Nonempty
    organization: Nonempty
    authority_tier: AuthorityTier
    priority_rank: Annotated[int, Field(ge=1, le=99)]
    evidence_grade: str | None
    recommendation_strength: str | None
    publish_date: date
    effective_date: date
    review_due_date: date
    anchor: SourceAnchor


class ApplicabilityScope(Model):
    specialty: Nonempty = "obstetrics"
    gestational_weeks_min: Week | None
    gestational_weeks_max: Week | None
    stages: Annotated[list[PregnancyStage], Field(min_length=1)]
    target_population: Nonempty
    exclusion_conditions: list[str]


class ConditionClause(Model):
    metric: Nonempty
    standard_code: str | None
    operator: Operator
    value: Scalar | list[str]
    unit: str | None


class CodedAction(Model):
    action_text: Nonempty
    action_type: Literal["diagnose", "medicate", "monitor", "refer_admit", "deliver", "educate"]
    standard_code: str | None
    dosage_spec: str | None


class ContraindicationItem(Model):
    item_name: Nonempty
    standard_code: Nonempty
    severity: Literal["absolute", "relative"]
    reason: Nonempty


class StructuredClinicalLogic(Model):
    conditions: list[ConditionClause]
    condition_combinator: Literal["AND", "OR", "CUSTOM_JSON_LOGIC"]
    recommended_actions: list[CodedAction]
    contraindications: list[ContraindicationItem]
    is_red_flag: bool
    deterministic_rule_id: str | None


class PatientExpression(Model):
    summary: Nonempty
    action_guide: Nonempty
    red_flag_prompts: list[Nonempty]
    prohibited_actions: list[Nonempty]
    safety_disclaimer: str


class DualLayerExpression(Model):
    clinician_layer: Nonempty
    patient_layer: PatientExpression


class GraphTriple(Model):
    subject_code: Nonempty
    subject_name: Nonempty
    predicate: Predicate
    object_code: Nonempty
    object_name: Nonempty


class ReviewSignature(Model):
    reviewer_id: Nonempty
    role: Nonempty
    decision: Nonempty
    modified_fields: list[str]
    review_duration_sec: Annotated[int, Field(ge=0)]
    timestamp: datetime
    review_comment: str | None = None
    reviewed_content_sha256: Digest | None = None


class ReviewArbitration(Model):
    reviewer_id: Nonempty
    role: Nonempty
    decision: Literal["uphold_rejection", "reopen_review"]
    reason: Nonempty
    reviewed_content_sha256: Digest
    after_review_count: Annotated[int, Field(ge=0)]
    timestamp: datetime


class GovernanceRecord(Model):
    extractor_version: Nonempty
    reviews: list[ReviewSignature]
    arbitrations: list[ReviewArbitration] = Field(default_factory=list)


class KnowledgeEntry(Model):
    entry_id: EntryId
    pack_id: Nonempty
    version: SemVer
    clinical_topic: Nonempty
    knowledge_level: KnowledgeLevel
    knowledge_type: KnowledgeType
    status: EntryStatus
    source: SourceMetadata
    applicability: ApplicabilityScope
    structured_logic: StructuredClinicalLogic
    dual_expression: DualLayerExpression
    graph_relations: list[GraphTriple]
    conflict_group_id: str | None
    governance: GovernanceRecord


class PathwayNode(Model):
    node_id: Nonempty
    title: Nonempty
    node_type: Literal["start", "decision", "action", "monitor_wait", "escalate", "terminal"]
    entry_ids: list[EntryId]
    rule_id: Nonempty | None
    time_window_min: Annotated[int, Field(gt=0)] | None
    required_checks: list[Nonempty]


class PathwayTransition(Model):
    from_node_id: Nonempty
    to_node_id: Nonempty
    condition_logic: dict | None
    priority: int


class ClinicalPathway(Model):
    pathway_id: Nonempty
    pack_id: Nonempty
    version: SemVer
    title: Nonempty
    applicability: ApplicabilityScope
    status: EntryStatus
    start_node_id: Nonempty
    nodes: list[PathwayNode]
    transitions: list[PathwayTransition]
    governance: GovernanceRecord


class PackManifest(Model):
    pack_id: Nonempty
    name: Nonempty
    version: SemVer
    specialty: Nonempty
    description: str
    created_at: datetime
    knowledge_cutoff_date: date
    entry_counts_by_level: dict[KnowledgeLevel, Annotated[int, Field(ge=0)]]
    terminology_versions: dict[str, str]
    content_sha256: Digest


class ValidationIssue(Model):
    code: str
    message: str
    entry_ids: list[str] = Field(default_factory=list)
    path: str | None = None


class ValidationReport(Model):
    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)

    @computed_field
    @property
    def passed(self) -> bool:
        return not self.errors


def export_schemas(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, model in (("manifest", PackManifest), ("entry", KnowledgeEntry), ("pathway", ClinicalPathway)):
        schema = json.dumps(model.model_json_schema(), ensure_ascii=False, indent=2)
        (directory / f"{name}.schema.json").write_text(schema + "\n", encoding="utf-8")
