"""Document-level retrieval baselines over the same full corpus."""

from dataclasses import dataclass

import numpy as np

from ckk.models import KnowledgeEntry
from ckk.retriever import dense_scores, lexical_scores, rrf


@dataclass(frozen=True)
class Chunk:
    text: str
    entry_ids: list[str]


def chunks(entries: list[KnowledgeEntry], *, by_section: bool):
    documents = {}
    for entry in entries:
        source, expression = entry.source, entry.dual_expression
        section = source.anchor.section_path if by_section else ""
        doc_id = (source.source_id, section, entry.status)
        text = (f"{source.title}\n{source.anchor.section_path}\n"
                f"[{entry.entry_id}] {source.anchor.verbatim_quote}\n{expression.clinician_layer}\n")
        documents.setdefault(doc_id, []).append((entry.entry_id, text))
    for blocks in documents.values():
        text = "".join(characters for _, characters in blocks)
        if by_section:
            yield Chunk(text, [key for key, _ in blocks])
            continue
        positions = []
        end = 0
        for key, characters in blocks:
            positions.append((key, end, end + len(characters)))
            end += len(characters)
        for start in range(0, len(text), 512):
            stop = start + 512
            yield Chunk(text[start:stop], [key for key, left, right in positions if left < stop and right > start])


class DocumentRAG:
    def __init__(self, entries: list[KnowledgeEntry], embed, *, hybrid: bool):
        self.chunks = list(chunks(entries, by_section=hybrid))
        self.text = [chunk.text for chunk in self.chunks]
        self.hybrid = hybrid
        self.embed = embed
        self.vectors = self.embed(self.text)

    def retrieve(self, query, k=5):
        dense = dense_scores(self.embed([query])[0], self.vectors)
        scores = rrf(dense) + rrf(lexical_scores(query, self.text)) if self.hybrid else dense
        indices = np.argsort(-scores, kind="stable")[:k]
        return [
            {"text": self.chunks[index].text, "entry_ids": self.chunks[index].entry_ids,
             "score": float(scores[index])}
            for index in indices
        ]
