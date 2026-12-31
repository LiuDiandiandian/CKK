import base64
import hashlib
from types import SimpleNamespace

import pymupdf
import pytest
from typer.testing import CliRunner

from ckk.cli import app
from ckk.llm_client import CALL_AUDIT, LLMClient
from ckk.parser import parse_source


def png(size, color):
    image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, size, size), False)
    image.clear_with(color)
    return image.tobytes("png")


def test_independent_image(tmp_path):
    image = png(160, 60)
    path = tmp_path / "流程图.png"
    path.write_bytes(image)
    quote = "如果测试条件成立 → 进入下一分支。"

    def transcribe(raw, mime, prompt):
        assert raw == image and mime == "image/png"
        assert all(phrase in prompt for phrase in ("箭头方向", "禁忌", "Markdown", "NON_CLINICAL_IMAGE"))
        return quote

    anchor, = parse_source(path, vision_fn=transcribe, enable_multimodal=True)
    assert anchor.doc_file == path.name and anchor.section_path == "图像转录"
    assert anchor.modality == "image_vlm" and anchor.page is None
    assert anchor.span_start is None and anchor.span_end is None
    assert anchor.image_sha256 == hashlib.sha256(image).hexdigest()
    assert anchor.verbatim_quote == quote
    assert anchor.quote_sha256 == hashlib.sha256(quote.encode("utf-8")).hexdigest()
    with pytest.raises(ValueError, match="--multimodal"):
        parse_source(path)


def test_embedded_images_and_watermarks(tmp_path):
    valid, decorative, logo = png(160, 60), png(30, 130), png(160, 230)
    path = tmp_path / "embedded.pdf"
    text = "A deterministic text layer for testing. It has more than fifty alphanumeric characters."
    with pymupdf.open() as pdf:
        for index in range(2):
            page = pdf.new_page()
            page.insert_text((30, 40), text)
            page.insert_image(pymupdf.Rect(30, 60, 190, 220), stream=valid)
            if index:
                continue
            page.insert_image(pymupdf.Rect(220, 60, 250, 90), stream=decorative)
            page.insert_image(pymupdf.Rect(280, 60, 440, 220), stream=logo)
        pdf.save(path)
    calls = []

    def transcribe(raw, mime, prompt):
        pixmap = pymupdf.Pixmap(raw)
        center = pixmap.pixel(70, 70)[0]
        calls.append(center)
        return "NON_CLINICAL_IMAGE" if center == 230 else "流程图转录"

    anchors = parse_source(path, vision_fn=transcribe, enable_multimodal=True)
    plain = parse_source(path)
    assert [item for item in anchors if item.modality == "text"] == plain
    visual, = [item for item in anchors if item.modality == "image_vlm"]
    assert visual.page == 1 and visual.section_path == "第1页 / 图像与流程图"
    assert sorted(calls) == [60, 230]


def test_scanned_pdf_entire_page_at_200_dpi(tmp_path):
    path = tmp_path / "scan.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=288, height=360)
        page.insert_image(page.rect, stream=png(160, 100))
        pdf.save(path)

    def transcribe(raw, mime, prompt):
        assert mime == "image/png"
        image = pymupdf.Pixmap(raw)
        assert (image.width, image.height) == (800, 1000)
        return "| 原列 | 数值 |\n|---|---|\n| 示例 | 1 |"

    with pytest.raises(ValueError, match="No extractable text"):
        parse_source(path)
    anchor, = parse_source(path, vision_fn=transcribe, enable_multimodal=True)
    assert anchor.page == 1 and anchor.modality == "page_vlm"
    assert anchor.span_start is None and anchor.span_end is None


def test_vision_sqlite_and_audit_exclude_base64(tmp_path, monkeypatch):
    monkeypatch.setenv("CKK_CACHE_DB", str(tmp_path / "llm.sqlite"))
    monkeypatch.setenv("CKK_MAIN_MODEL", "vision-capable-main")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("CKK_VISION_MODEL", "")
    client = LLMClient(tmp_path / ".env")
    assert client.endpoints["vision"] == client.endpoints["main"]
    image = png(160, 50)

    def create(**request):
        requests.append(request)
        return SimpleNamespace(model="vision-capable-main", usage=None, choices=[
            SimpleNamespace(message=SimpleNamespace(content="流图转录"), finish_reason="stop"),
        ])

    requests = []
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client.clients["vision"] = fake
    audit = []
    token = CALL_AUDIT.set(audit)
    try:
        assert not client.complete_vision(image, "image/png", "fixed prompt").cached
        second = LLMClient(tmp_path / ".env")
        second.clients["vision"] = fake
        assert second.complete_vision(image, "image/png", "fixed prompt").cached
        assert not second.complete_vision(image, "image/png", "different prompt").cached
    finally:
        CALL_AUDIT.reset(token)
    assert len(requests) == 2 and requests[0]["temperature"] == 0
    url = requests[0]["messages"][0]["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == image
    assert audit[0]["request"]["image_sha256"] == hashlib.sha256(image).hexdigest()
    assert "base64," not in str(audit)


def test_cli_image_opt_in_and_output_alias(tmp_path, monkeypatch):
    path = tmp_path / "example.png"
    output = tmp_path / "anchors.jsonl"
    path.write_bytes(png(160, 30))

    def complete(self, image, mime, prompt):
        return SimpleNamespace(content="源图转录")

    monkeypatch.setattr(LLMClient, "complete_vision", complete)
    monkeypatch.setenv("CKK_CACHE_DB", str(tmp_path / "db.sqlite"))
    runner = CliRunner()
    result = runner.invoke(app, ["parse", str(path), "--multimodal", "--out", str(output)])
    assert result.exit_code == 0, result.exception
    assert '"modality":"image_vlm"' in output.read_text(encoding="utf-8")
