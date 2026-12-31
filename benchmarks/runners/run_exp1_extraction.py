"""Stage 3: four extraction arms and the negative-entry challenge."""

from ckk.extractor import Extractor
from ckk.models import SourceMetadata
from ckk.pack_loader import canonical
from ckk.validator import validate_entries

from .common import dataset, initialize, run_group

GROUPS = {
    "E0_ZeroShot_JSON": "zero_shot",
    "E1_Schema_Only": "schema",
    "E2_CKK_No_Repair": "validate",
    "E3_CKK_Full_Pipeline": "full",
}
NEGATIVE_GROUP = "Negative_Validation"


def negatives(case, group):
    report = validate_entries([case["dirty_entry"], *case["counterpart_entries"]], strict=True)
    return {"validation": report.model_dump(mode="json")}


def run(session=None):
    from benchmarks.metrics.summarize import stage_one_table

    client, kernel, run_id = session or initialize()
    extractor = Extractor(client, kernel.rule_engine.terminology)
    rows = dataset("bench_extraction.jsonl")
    positive = [case for case in rows if case["kind"] == "positive"]
    negative = [case for case in rows if case["kind"] == "negative"]

    def predict(case, group):
        source = SourceMetadata.model_validate_json(canonical(case["source_meta"]))
        gold = case["ground_truth_entry"]
        result = extractor.extract(
            source, f"CKP-EXP-EXT-{int(case['sample_id'].split('-')[-1]):04d}",
            gold["pack_id"], mode=GROUPS[group], raw_text=case["raw_text_or_table"]
        )
        first, last = result["attempts"][0]["prediction"], result["prediction"]
        return {**result, "first_validation": validate_entries([first]).model_dump(mode="json"),
                "final_validation": validate_entries([last]).model_dump(mode="json")}

    for group in GROUPS:
        run_group("exp1", group, positive, predict, run_id)
    run_group("exp1", NEGATIVE_GROUP, negative, negatives, run_id)
    stage_one_table()


if __name__ == "__main__":
    run()
