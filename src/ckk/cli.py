import json
import shutil
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import typer
import yaml

from .models import export_schemas

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
review_app = typer.Typer(no_args_is_help=True)
app.add_typer(review_app, name="review", help="Export, import and summarize human reviews.")


@app.command()
def init(pack_dir: Path):
    """Initialize a knowledge package directory."""
    pack_dir.mkdir()
    for name in ("entries", "rules", "pathways", "sources", "schema", "terminology", "tests"):
        (pack_dir / name).mkdir()
    from .pack_loader import content_hash

    now = datetime.now(timezone.utc)
    manifest = {
        "pack_id": pack_dir.name, "name": pack_dir.name, "version": "0.1.0",
        "specialty": "obstetrics", "description": "", "created_at": now.isoformat(),
        "knowledge_cutoff_date": now.date().isoformat(), "entry_counts_by_level": {},
        "terminology_versions": {}, "content_sha256": content_hash(pack_dir),
    }
    (pack_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest, allow_unicode=True), encoding="utf-8")
    schemas(pack_dir / "schema")


@app.command()
def validate(pack_dir: Path, strict: bool = False, research: bool = False):
    """Validate an OpenCKP knowledge package."""
    from .validator import validate_pack

    report = validate_pack(pack_dir, strict=strict, research=research)
    typer.echo(report.model_dump_json(indent=2))
    if not report.passed:
        raise typer.Exit(1)


@app.command()
def schemas(output: Path = Path("spec")):
    """Export JSON Schema and SHACL artifacts."""
    export_schemas(output)
    shacl = files("ckk").joinpath("core-medical.shacl.ttl").read_text(encoding="utf-8")
    (output / "core-medical.shacl.ttl").write_text(shacl, encoding="utf-8")


@app.command()
def parse(
    source: Path,
    output: Path = typer.Option(Path("span_anchors.jsonl"), "--out", "--output"),
    multimodal: bool = typer.Option(False, "--multimodal/--no-multimodal"),
):
    """Parse a source document into anchored blocks."""
    from .parser import parse_source

    vision_fn = None
    if multimodal and source.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".webp"}:
        from .llm_client import LLMClient

        client = LLMClient()

        def vision_fn(image: bytes, mime: str, prompt: str) -> str:
            return client.complete_vision(image, mime, prompt).content

    anchors = parse_source(source, vision_fn=vision_fn, enable_multimodal=multimodal)
    output.write_text("".join(anchor.model_dump_json() + "\n" for anchor in anchors), encoding="utf-8")


@app.command()
def extract(source_metadata: Path, entry_id: str, pack_dir: Path,
            output: Path = typer.Option(Path("draft_entry.json"))):
    """Extract a draft entry from one pre-registered source anchor."""
    from .extractor import Extractor
    from .llm_client import LLMClient
    from .models import SourceMetadata
    from .pack_loader import canonical, read_data
    from .terminology import Terminology

    source = SourceMetadata.model_validate_json(canonical(read_data(source_metadata)))
    mapping = pack_dir / "terminology/mappings.csv"
    extractor = Extractor(LLMClient(), Terminology([mapping] if mapping.is_file() else []))
    result = extractor.extract(source, entry_id, read_data(pack_dir / "manifest.yaml")["pack_id"])
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not result["attempts"][-1]["report"]["passed"]:
        raise typer.Exit(1)


def _test_cases(pack_dir: Path, *, research: bool = False) -> tuple[int, list[str]]:
    from .mcp_server import Kernel
    from .pack_loader import read_optional

    kernel = Kernel([pack_dir], research=research)
    cases = read_optional(pack_dir / "tests/rule_cases.yaml", [])
    failed = []
    for case in cases:
        result = kernel.rule_engine.evaluate(
            case["patient_metrics"], case.get("proposed_medications"), case.get("patient_context"),
        ).model_dump(mode="json")
        expected = case["expected"]
        if any(result.get(key) != value for key, value in expected.items()):
            failed.append(case["case_id"])
    return len(cases), failed


@app.command()
def test(pack_dir: Path, research: bool = False):
    """Run the package's deterministic rule cases."""
    count, failed = _test_cases(pack_dir, research=research)
    typer.echo(json.dumps({"cases": count, "failed": failed}, ensure_ascii=False))
    if not count or failed:
        raise typer.Exit(1)


@app.command()
def build(pack_dir: Path, output: Path):
    """Validate, run regression cases, and build a versioned package directory."""
    from .pack_loader import content_hash, read_data
    from .validator import validate_pack

    output = output.resolve()
    if output.exists() or output.is_relative_to(pack_dir.resolve()):
        raise typer.BadParameter("Choose a new output path outside the source package.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / "package"
        shutil.copytree(pack_dir, staged)
        manifest_file = staged / "manifest.yaml"
        manifest = read_data(manifest_file)
        manifest["content_sha256"] = content_hash(staged)
        manifest_file.write_text(yaml.safe_dump(manifest, allow_unicode=True), encoding="utf-8")
        report = validate_pack(staged, strict=True)
        if not report.passed:
            typer.echo(report.model_dump_json(indent=2))
            raise typer.Exit(1)
        count, failed = _test_cases(staged)
        if not count or failed:
            typer.echo(json.dumps({"cases": count, "failed": failed}, ensure_ascii=False))
            raise typer.Exit(1)
        staged.rename(output)
    typer.echo(str(output))


@app.command()
def diff(before: Path, after: Path):
    """Show entry and rules changes between package versions."""
    from .pack_loader import diff_packs, load_pack

    typer.echo(json.dumps(diff_packs(load_pack(before), load_pack(after)), ensure_ascii=False, indent=2))


@app.command()
def probe():
    """Check main, independent judge, and embedding connectivity."""
    from .llm_client import LLMClient

    try:
        result = LLMClient().probe()
    except Exception as error:
        typer.echo(f"预检失败。请核对 .env 中的模型配置和配额。{type(error).__name__}: {error}", err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@review_app.command("export")
def review_export(pack_dir: Path, output: Path = typer.Option(..., "--out"), only_pending: bool = False):
    """Export entry and pathway review rows."""
    from .review_workflow import export_review_sheet

    try:
        count = export_review_sheet(pack_dir, output, only_pending=only_pending)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise typer.BadParameter(str(error)) from None
    typer.echo(json.dumps({"exported": count, "output": str(output)}, ensure_ascii=False))


@review_app.command("import")
def review_import(pack_dir: Path, review_sheet: Path):
    """Import human signatures and validate the updated package before publication."""
    from .review_workflow import import_review_sheet

    try:
        count = import_review_sheet(pack_dir, review_sheet)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise typer.BadParameter(str(error)) from None
    typer.echo(json.dumps({"imported": count}, ensure_ascii=False))


@review_app.command("stats")
def review_stats(pack_dir: Path):
    """Report human review rates, timing and paired agreement."""
    from .review_workflow import review_statistics

    try:
        report = review_statistics(pack_dir)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise typer.BadParameter(str(error)) from None
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))


@review_app.command("web")
def review_web(pack_dir: Path, reviewers: Path | None = typer.Option(None, "--reviewers"),
               port: int = typer.Option(8765, min=1024, max=65535)):
    """Start the local Web expert review studio for one package."""
    try:
        import uvicorn
        from .review_studio import create_app, load_reviewers
    except ImportError as error:
        typer.echo("请先安装 Web 依赖：python -m pip install -e '.[web]'", err=True)
        raise typer.Exit(1) from error
    try:
        studio = create_app(pack_dir, load_reviewers(reviewers) if reviewers else None)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise typer.BadParameter(str(error)) from None
    uvicorn.run(studio, host="127.0.0.1", port=port, access_log=False)
