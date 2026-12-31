"""Assemble evidence-bound clinical and patient expressions."""

import re

from .models import Audience, KnowledgeEntry

_JARGON = re.compile(r"\b(?:HELLP|OGTT|ACEI|ARB|SI|HDP|PPH|GDM|PGDM)\b")
CITATION = re.compile(r"\[(CKP-[A-Z0-9-]+)\]")


def patient_display(text: str) -> str:
    return re.sub(r"[ \t]+(?=[。！？；，\n]|$)", "", CITATION.sub("", text)).strip()


def unexplained_jargon(text: str) -> list[str]:
    text = patient_display(text)
    return [
        match.group() for match in _JARGON.finditer(text)
        if not re.match(r"\s*[（(][^）)\n]*[\u3400-\u9fff]", text[match.end():])
        and not re.search(r"[\u3400-\u9fff]{2,}[（(]$", text[:match.start()])
    ]


def assemble(entries: list[KnowledgeEntry], target: Audience) -> dict:
    expressions = []
    for entry in entries:
        layers = entry.dual_expression
        payload = (
            {"text": layers.clinician_layer}
            if target == "clinician"
            else layers.patient_layer.model_dump(mode="json")
        )
        expressions.append({"entry_id": entry.entry_id, **payload})
    return {"target_layer": target, "expressions": expressions}
