"""Schema-guided extraction with bounded validation feedback."""

from dataclasses import dataclass

from .llm_client import LLMClient, StructuredOutputError, parse_object
from .models import (
    ApplicabilityScope, DualLayerExpression, GraphTriple, KnowledgeEntry, KnowledgeType, Model,
    SourceMetadata, StructuredClinicalLogic,
)
from .pack_loader import canonical
from .terminology import Terminology
from .validator import validate_entries


class ExtractedFields(Model):
    clinical_topic: str
    knowledge_type: KnowledgeType
    applicability: ApplicabilityScope
    structured_logic: StructuredClinicalLogic
    dual_expression: DualLayerExpression
    graph_relations: list[GraphTriple]


@dataclass
class Extractor:
    client: LLMClient
    terminology: Terminology

    def extract(self, source: SourceMetadata, entry_id: str, pack_id: str, *,
                mode: str = "full", raw_text: str | None = None) -> dict:
        if mode not in {"zero_shot", "schema", "validate", "full"}:
            raise ValueError(f"Unknown extraction mode: {mode}")
        instruction = (
            "从给定产科指南原文结构化抽取一个主要条目，保留适用人群、孕周、条件、"
            "单位、推荐动作、禁忌与红旗，并写出专业与患者层表达。只依据提供的原文，"
            "不推测缺失事实、单位、剂量或编码。没有确定性规则 ID，使用 null。"
        )
        if mode == "zero_shot":
            instruction += (
                "输出 JSON 对象，键包括 clinical_topic、knowledge_type、applicability、"
                "structured_logic、dual_expression 和 graph_relations。"
            )
        messages = [{"role": "system", "content": instruction}, {"role": "user", "content": canonical({
            "source": source.model_dump(mode="json"),
            "text": raw_text if raw_text is not None else source.anchor.verbatim_quote,
        })}]
        attempts = []
        for attempt in range(3 if mode == "full" else 1):
            valid_fields = True
            if mode == "zero_shot":
                completion = self.client.complete(messages)
                try:
                    fields = parse_object(completion.content)
                except ValueError:
                    fields = {}
            else:
                try:
                    parsed, completion = self.client.structured(messages, ExtractedFields)
                    fields = parsed.model_dump(mode="json")
                except StructuredOutputError as error:
                    completion = error.completion
                    valid_fields = False
                    try:
                        fields = parse_object(completion.content)
                    except ValueError:
                        fields = {}
            identity = {
                "entry_id": entry_id, "pack_id": pack_id, "version": "0.1.0", "status": "draft",
                "knowledge_level": "L1", "source": source.model_dump(mode="json"),
                "conflict_group_id": None, "governance": {"extractor_version": "0.1.0", "reviews": []},
            }
            if mode in {"validate", "full"} and valid_fields:
                self._align(fields)
            prediction = {**fields, **identity}
            report = validate_entries([prediction], strict=True) if mode in {"validate", "full"} else None
            attempts.append({
                "attempt": attempt + 1, "prediction": prediction, "response": completion.content,
                "usage": completion.usage, "model": completion.model, "cached": completion.cached,
                "report": report.model_dump(mode="json") if report else None,
            })
            if report is None or report.passed:
                break
            messages.extend([
                {"role": "assistant", "content": canonical(fields)},
                {"role": "user", "content": "根据校验报告及原文修复 JSON：" + report.model_dump_json()},
            ])
        return {"prediction": prediction, "attempts": attempts}

    def _align(self, fields: dict) -> None:
        logic = fields["structured_logic"]
        for clause in logic["conditions"]:
            code = self.terminology.align(clause["metric"], "LOINC", fuzzy=True)
            if code:
                clause["standard_code"] = code
        for action in logic["recommended_actions"]:
            system = "ATC" if action["action_type"] == "medicate" else None
            code = self.terminology.align(action["action_text"], system, fuzzy=True)
            if code:
                action["standard_code"] = code
        for item in logic["contraindications"]:
            code = self.terminology.align(item["item_name"], "ATC", fuzzy=True)
            if code:
                item["standard_code"] = code
