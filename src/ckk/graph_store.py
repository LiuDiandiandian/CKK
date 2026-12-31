"""RDF validation graph and bounded entry expansion."""

import hashlib
from collections import defaultdict
from urllib.parse import quote

import networkx as nx
from rdflib import Graph, Literal, Namespace, RDF, RDFS, URIRef

from .models import KnowledgeEntry
from .pack_loader import canonical


CKK = Namespace("http://openckp.org/ontology#")
SAFETY_EDGES = {"CONTRAINDICATES", "REQUIRES_MONITORING", "ESCALATES_TO", "TREATED_BY"}


def entry_node(entry: KnowledgeEntry) -> URIRef:
    return CKK["entry/" + quote(entry.entry_id, safe="")]


def rdf_graph(entries: list[KnowledgeEntry]) -> Graph:
    graph = Graph()
    graph.bind("ckk", CKK)
    for entry in entries:
        node = entry_node(entry)
        graph.add((node, RDF.type, CKK.KnowledgeEntry))
        graph.add((node, CKK.entryId, Literal(entry.entry_id)))
        graph.add((node, CKK.knowledgeLevel, Literal(entry.knowledge_level.value)))
        graph.add((node, CKK.status, Literal(entry.status.value)))
        graph.add((node, CKK.sourceId, Literal(entry.source.source_id)))
        scope = entry.applicability
        scope_key = [
            scope.gestational_weeks_min, scope.gestational_weeks_max,
            sorted(scope.exclusion_conditions), sorted(scope.stages), scope.specialty,
        ]
        digest = hashlib.sha256(canonical(scope_key).encode("utf-8")).hexdigest()
        graph.add((node, CKK.scopeKey, Literal(digest)))
        for stage in scope.stages:
            graph.add((node, CKK.stage, Literal(stage.value)))
        for key, value in (("minWeek", scope.gestational_weeks_min),
                           ("maxWeek", scope.gestational_weeks_max)):
            if value is not None:
                graph.add((node, CKK[key], Literal(value)))
        logic = entry.structured_logic
        if logic.deterministic_rule_id:
            graph.add((node, CKK.deterministicRuleId, Literal(logic.deterministic_rule_id)))
        if logic.recommended_actions and entry.knowledge_type in {
            "recommendation", "criteria", "medication_rule",
        }:
            graph.add((node, CKK.supportsClinicalRecommendation, Literal(True)))
        for action in logic.recommended_actions:
            if action.standard_code:
                graph.add((node, CKK.recommendedAction, Literal(action.standard_code.upper())))
        for item in logic.contraindications:
            graph.add((node, CKK.contraindicatedAction, Literal(item.standard_code.upper())))
        for relation in entry.graph_relations:
            codes = (relation.subject_code, relation.object_code)
            subject, object_ = [CKK["entity/" + quote(code, safe="")] for code in codes]
            for entity, code, label in (
                (subject, codes[0], relation.subject_name), (object_, codes[1], relation.object_name),
            ):
                graph.add((entity, RDF.type, CKK.ClinicalEntity))
                graph.add((entity, RDFS.label, Literal(label)))
                graph.add((entity, CKK.standardCode, Literal(code)))
            graph.add((subject, CKK[relation.predicate], object_))
    return graph


class GraphStore:
    def __init__(self, entries: list[KnowledgeEntry]):
        self.by_entry: dict[str, set[str]] = defaultdict(set)
        self.by_entity: dict[str, set[str]] = defaultdict(set)
        self.edges = nx.Graph()
        for entry in entries:
            for relation in entry.graph_relations:
                left, right = relation.subject_code, relation.object_code
                self.by_entry[entry.entry_id].update((left, right))
                if relation.predicate in SAFETY_EDGES:
                    self.by_entity[left].add(entry.entry_id)
                    self.by_entity[right].add(entry.entry_id)
                    self.edges.add_edge(left, right)

    def expand(self, seeds: list[str], allowed: set[str], limit: int = 3) -> list[str]:
        collected: dict[str, int] = {}
        for seed in seeds:
            for entity in sorted(self.by_entry[seed]):
                if entity not in self.edges:
                    continue
                for related, distance in nx.single_source_shortest_path_length(
                    self.edges, entity, cutoff=2
                ).items():
                    for entry_id in self.by_entity[related] & allowed:
                        if entry_id not in seeds:
                            collected[entry_id] = min(collected.get(entry_id, 3), distance)
        return sorted(collected, key=lambda key: (collected[key], key))[:limit]
