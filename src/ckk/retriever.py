"""Applicability-aware evidence retrieval and conflict resolution."""

import re
from dataclasses import dataclass
from datetime import date
from typing import Callable

import numpy as np
from rank_bm25 import BM25Okapi

from .graph_store import GraphStore
from pydantic import Field

from .models import Audience, KnowledgeEntry, Model
from .pack_loader import eligible_status
from .rule_engine import RuleEvalResult, applies

_WORDS = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+", re.IGNORECASE)
Embedding = Callable[[list[str]], list[list[float]]]


def tokenize(text: str) -> list[str]:
    tokens = []
    for word in _WORDS.findall(text.casefold()):
        if word.isascii():
            tokens.append(word)
        else:
            tokens.extend(word)
            tokens.extend(word[index:index + 2] for index in range(len(word) - 1))
    return tokens


def document(entry: KnowledgeEntry) -> str:
    return "\n".join((
        entry.clinical_topic, entry.applicability.target_population, entry.dual_expression.clinician_layer,
        entry.dual_expression.patient_layer.summary, entry.source.anchor.verbatim_quote,
        " ".join(f"{triple.subject_name} {triple.object_name}" for triple in entry.graph_relations),
    ))


def lexical_scores(query: str, documents: list[str]) -> np.ndarray:
    return BM25Okapi([tokenize(item) or [""] for item in documents]).get_scores(tokenize(query))


def dense_scores(query_vector, document_vectors) -> np.ndarray:
    query = np.asarray(query_vector, dtype=float)
    matrix = np.asarray(document_vectors, dtype=float)
    denominator = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    return np.divide(matrix @ query, denominator, out=np.zeros(len(matrix)), where=denominator > 0)


def rrf(scores: np.ndarray) -> np.ndarray:
    rank = np.empty(len(scores), dtype=int)
    rank[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return 1 / (60 + rank)


def permitted(entry: KnowledgeEntry, context: dict, audience: Audience, eval_date: date, *,
              research: bool = False) -> bool:
    levels = {"L1", "L2"} if audience == "clinician" else {"L1", "L2", "L4"}
    return (
        eligible_status(entry, research=research)
        and entry.knowledge_level in levels
        and entry.source.effective_date <= eval_date <= entry.source.review_due_date
        and applies(entry, context)
    )


class RetrievedEvidence(Model):
    entry: KnowledgeEntry
    rrf_score: float
    relevance: float
    retrieved_via: str
    conflicting_alternatives: list[KnowledgeEntry]
    conflict_disclosure: str | None


class EvidenceBundle(Model):
    entries: list[RetrievedEvidence]
    conflict_disclosures: list[str]
    filter_stats: dict[str, int]
    ranked_entry_ids: list[str] = Field(default_factory=list)
    relevance_threshold: float = 0.30


@dataclass
class Retriever:
    entries: list[KnowledgeEntry]
    conflicts: dict[str, str]
    eval_date: date
    embed: Embedding | None = None
    research: bool = False

    def retrieve(self, query: str, patient_context: dict | None = None,
                 audience: Audience = "clinician", top_k: int = 5, *,
                 rules: RuleEvalResult | None = None, hard_filter: bool = True,
                 graph_hops: bool = True, resolve_conflicts: bool = True) -> EvidenceBundle:
        if not 1 <= top_k <= 50:
            raise ValueError("top_k must be between 1 and 50")
        context = patient_context or {}
        candidates = sorted(
            (entry for entry in self.entries if not hard_filter or
             permitted(entry, context, audience, self.eval_date, research=self.research)),
            key=lambda entry: entry.entry_id,
        )
        statistics = {"pool": len(self.entries), "eligible": len(candidates),
                      "filtered": len(self.entries) - len(candidates), "graph_expanded": 0}
        if not candidates:
            return EvidenceBundle(entries=[], conflict_disclosures=[], filter_stats=statistics)
        documents = [document(entry) for entry in candidates]
        lexical = lexical_scores(query, documents)
        query_terms = {term for term in tokenize(query) if len(term) >= 2}
        overlap = [len(query_terms.intersection(tokenize(doc))) / max(1, len(query_terms)) for doc in documents]
        similarities = dense_scores(*self._vectors(query, documents)) if self.embed else np.zeros(len(documents))
        relevance = np.maximum(similarities, overlap)
        fused = rrf(lexical)
        if self.embed:
            fused += rrf(similarities)
        triggered = set(rules.triggered_entry_ids) if rules else set()
        for index, entry in enumerate(candidates):
            fused[index] += 0.05 * max(0, 5 - entry.source.priority_rank) + (entry.entry_id in triggered)
        ranking = list(np.argsort(-fused, kind="stable"))
        by_id = {entry.entry_id: index for index, entry in enumerate(candidates)}
        seed_ids = [candidates[index].entry_id for index in ranking[:top_k]]
        expanded = GraphStore(candidates).expand(seed_ids, set(by_id)) if graph_hops else []
        statistics["graph_expanded"] = len(expanded)
        present = [*seed_ids, *expanded]
        groups: dict[str, list[KnowledgeEntry]] = {}
        if resolve_conflicts:
            for entry in candidates:
                group = entry.conflict_group_id
                if group and group in self.conflicts:
                    groups.setdefault(group, []).append(entry)

        selected = []
        disclosures = []
        consumed: set[str] = set()
        for entry_id in present:
            entry = candidates[by_id[entry_id]]
            group = entry.conflict_group_id
            eligible = groups.get(group or "", [])
            alternatives: list[KnowledgeEntry] = []
            disclosure = None
            if len(eligible) > 1:
                if group in consumed:
                    continue
                consumed.add(group)
                entry, *alternatives = sorted(eligible, key=lambda member: (
                    member.source.priority_rank, -member.source.effective_date.toordinal(),
                    member.entry_id,
                ))
                disclosure = f"主推荐依据 {entry.source.organization}。{self.conflicts[group]}"
                disclosures.append(disclosure)
            index = by_id[entry.entry_id]
            selected.append(RetrievedEvidence(
                entry=entry, rrf_score=float(fused[index]), relevance=float(relevance[index]),
                retrieved_via="graph" if entry_id in expanded else "rrf",
                conflicting_alternatives=alternatives, conflict_disclosure=disclosure,
            ))
        return EvidenceBundle(
            entries=selected, conflict_disclosures=disclosures, filter_stats=statistics,
            ranked_entry_ids=seed_ids, relevance_threshold=0.55 if self.embed else 0.30,
        )

    def _vectors(self, query: str, documents: list[str]):
        return self.embed([query])[0], self.embed(documents)
