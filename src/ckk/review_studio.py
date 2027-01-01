"""Loopback-only Web expert review over the OpenCKP review workflow."""

import hashlib
import secrets
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .governance import (
    Asset, approved_reviewers, asset_digest, is_machine_reviewer, requires_dual_review, review_cycle_start,
)
from .models import ClinicalPathway, KnowledgeEntry, Model, Nonempty, SourceAnchor
from .pack_loader import canonical, load_pack, read_data
from .review_workflow import _PENDING, apply_review_rows, record_arbitration

_ASSETS = Path(__file__).with_name("review_studio_ui")
_TICKET_SECONDS = 3 * 60 * 60
_SOURCE_TYPES = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}


class Reviewer(Model):
    reviewer_id: Nonempty
    role: Nonempty
    token: Nonempty
    arbitrator: bool = False


class ReviewSubmission(Model):
    ticket: Nonempty
    decision: Literal["approved", "modified", "rejected"]
    modified_content: dict | None = None
    comment: str = ""


class ArbitrationSubmission(Model):
    revision: Nonempty
    review_count: int
    decision: Literal["uphold_rejection", "reopen_review"]
    reason: Nonempty


@dataclass(frozen=True)
class Ticket:
    value: str
    revision: str
    cycle_start: int
    opened_at: float


def load_reviewers(path: Path) -> list[Reviewer]:
    raw = read_data(path)
    if not isinstance(raw, list):
        raise ValueError("Reviewer configuration must be a list")
    return [Reviewer.model_validate_json(canonical(item)) for item in raw]


def _source_file(directory: Path, anchor: SourceAnchor) -> Path | None:
    source = Path(anchor.doc_file)
    if source.is_absolute() or source.drive:
        return None
    for candidate in (directory / source, directory / "sources" / source,
                      directory / "sources" / "documents" / source):
        resolved = candidate.resolve()
        if resolved.is_relative_to(directory) and resolved.suffix.lower() in _SOURCE_TYPES and resolved.is_file():
            return resolved
    return None


def _highlight(page, anchor: SourceAnchor) -> int:
    import pymupdf

    blocks = page.get_text("dict")["blocks"]
    if anchor.modality == "page_vlm":
        data = page.get_pixmap(dpi=200, alpha=False).tobytes("png")
        rects = [page.rect + (2, 2, -2, -2)] if hashlib.sha256(data).hexdigest() == anchor.image_sha256 else []
    elif anchor.image_sha256:
        rects = [pymupdf.Rect(block["bbox"]) for block in blocks if block["type"] == 1
                 and hashlib.sha256(block["image"]).hexdigest() == anchor.image_sha256]
    else:
        text = page.get_text()
        start, end = anchor.span_start, anchor.span_end
        if start is not None and end is not None and text[start:end] == anchor.verbatim_quote:
            rects, cursor = [], 0
            for block in blocks:
                for line in block.get("lines", []):
                    value = "".join(span["text"] for span in line["spans"])
                    position = text.find(value, cursor) if value else -1
                    if position < 0:
                        continue
                    cursor = position + len(value)
                    if position < end and cursor > start:
                        rects.append(pymupdf.Rect(line["bbox"]))
        else:
            snippets = [line.strip() for line in anchor.verbatim_quote.splitlines() if len(line.strip()) >= 4]
            rects = [rect for line in snippets[:24] if len(hits := page.search_for(line)) == 1 for rect in hits]
    for rect in rects:
        highlight = page.add_rect_annot(rect)
        highlight.set_colors(stroke=(0.87, 0.59, 0.06), fill=(1, 0.78, 0.19))
        highlight.set_opacity(0.23)
        highlight.update()
    return len(rects)


def create_app(directory: Path, reviewers: list[Reviewer] | None = None) -> FastAPI:
    directory = directory.resolve(strict=True)
    load_pack(directory)
    configured = reviewers or []
    identities = [reviewer.reviewer_id.strip().casefold() for reviewer in configured]
    if (any(not name for name in identities) or len(set(identities)) != len(configured)
            or len({reviewer.token for reviewer in configured}) != len(configured)
            or any(len(reviewer.token) < 24 or not reviewer.role.strip() or is_machine_reviewer(reviewer.role)
                   for reviewer in configured)):
        raise ValueError("Reviewer identities and tokens must be unique; use human roles and tokens of at least 24 characters")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.mount("/ui", StaticFiles(directory=_ASSETS), name="ui")
    tickets: dict[tuple[str, str, str], Ticket] = {}
    lock = Lock()

    @app.middleware("http")
    async def browser_policy(request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; "
            "object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    def identity(authorization: str | None = Header(default=None)) -> Reviewer | None:
        if not configured:
            return None
        scheme, _, value = (authorization or "").partition(" ")
        if scheme.lower() == "bearer":
            for reviewer in configured:
                if secrets.compare_digest(value.encode("utf-8"), reviewer.token.encode("utf-8")):
                    return reviewer
        raise HTTPException(status_code=401, detail="请输入专家审核令牌")

    def require_reviewer(reviewer):
        if reviewer is None:
            raise HTTPException(status_code=403, detail="当前为只读预览，请配置人工专家账号")
        return reviewer

    def require_arbitrator(reviewer):
        reviewer = require_reviewer(reviewer)
        if not reviewer.arbitrator:
            raise HTTPException(status_code=403, detail="该账号没有仲裁权限")
        return reviewer

    def pick(kind, key) -> tuple[Asset, list[KnowledgeEntry]]:
        pack = load_pack(directory)
        if kind == "entry":
            entry = next((value for value in pack.entries if value.entry_id == key), None)
            if entry:
                return entry, [entry]
        if kind == "pathway":
            pathway = next((value for value in pack.pathways if value.pathway_id == key), None)
            if pathway:
                rule_sources = {rule["rule_id"]: rule["entry_id"] for rule in pack.rules}
                ids = {key for node in pathway.nodes for key in [*node.entry_ids, rule_sources.get(node.rule_id)]}
                return pathway, [entry for entry in pack.entries if entry.entry_id in ids]
        raise HTTPException(status_code=404, detail="未找到审核资产")

    def visible(asset: Asset, reviewer: Reviewer | None) -> bool:
        return asset.status in _PENDING or bool(reviewer and reviewer.arbitrator and asset.status == "rejected")

    def can_review(asset: Asset, reviewer: Reviewer | None) -> bool:
        return bool(reviewer and asset.status in _PENDING
                    and reviewer.reviewer_id.strip().casefold() not in approved_reviewers(asset))

    @app.get("/")
    def home():
        return FileResponse(_ASSETS / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    @app.get("/vendor/mermaid.js", include_in_schema=False)
    def mermaid():
        return FileResponse(_ASSETS / "mermaid-11.12.0.min.js.gz", media_type="text/javascript",
                            headers={"Content-Encoding": "gzip"})

    @app.get("/api/config")
    def config():
        return {"authentication_required": bool(configured)}

    @app.get("/api/assets")
    def assets(reviewer: Reviewer | None = Depends(identity)):
        pack = load_pack(directory)
        pending, disputes = [], []
        for asset in (*pack.entries, *pack.pathways):
            if not visible(asset, reviewer):
                continue
            if isinstance(asset, ClinicalPathway):
                item = {"type": "pathway", "id": asset.pathway_id, "label": asset.title, "source": None}
            else:
                item = {"type": "entry", "id": asset.entry_id,
                        "label": asset.dual_expression.clinician_layer, "source": asset.source.title}
            item["dual_review"] = requires_dual_review(asset)
            if asset.status == "rejected":
                disputes.append(item)
            elif reviewer is None or can_review(asset, reviewer):
                pending.append(item)
        return {
            "pack": pack.manifest.name, "description": pack.manifest.description,
            "pending": pending, "disputes": disputes,
            "reviewer_id": reviewer.reviewer_id if reviewer else None,
            "arbitrator": bool(reviewer and reviewer.arbitrator),
        }

    @app.get("/api/assets/{kind}/{key}")
    def detail(kind: str, key: str, reviewer: Reviewer | None = Depends(identity)):
        asset, entries = pick(kind, key)
        if not visible(asset, reviewer):
            raise HTTPException(status_code=404, detail="该资产不在当前审阅范围内")
        revision = asset_digest(asset)
        anchors = [entry.source.anchor for entry in entries]
        started = None
        if can_review(asset, reviewer):
            started = Ticket(secrets.token_urlsafe(24), revision, review_cycle_start(asset), monotonic())
            with lock:
                expired = [tag for tag, ticket in tickets.items() if started.opened_at - ticket.opened_at > _TICKET_SECONDS]
                for tag in expired:
                    del tickets[tag]
                tickets[(reviewer.reviewer_id, kind, key)] = started
        arbitration = None
        if asset.status == "rejected":
            arbitration = {
                "reasons": [event.review_comment for event in asset.governance.reviews[review_cycle_start(asset):]
                            if event.decision == "rejected"],
                "review_count": len(asset.governance.reviews),
                "records": [event.model_dump(mode="json") for event in asset.governance.arbitrations],
            }
        return {
            "type": kind, "id": key, "revision": revision, "ticket": started.value if started else None,
            "content": asset.model_dump(mode="json", exclude={"governance", "status"}),
            "sources": [{
                "title": entry.source.title, "anchor": anchor.model_dump(mode="json"),
                "preview_available": _source_file(directory, anchor) is not None,
            } for entry, anchor in zip(entries, anchors)],
            "arbitration": arbitration,
        }

    @app.get("/api/assets/{kind}/{key}/page/{index}")
    def page_image(kind: str, key: str, index: int, page: int | None = None,
                   reviewer: Reviewer | None = Depends(identity)):
        import pymupdf

        asset, entries = pick(kind, key)
        if not visible(asset, reviewer) or not 0 <= index < len(entries):
            raise HTTPException(status_code=404, detail="来源不可用")
        anchor = entries[index].source.anchor
        source = _source_file(directory, anchor)
        if source is None:
            raise HTTPException(status_code=404, detail="未登记本地 PDF 或图片")
        if source.suffix.lower() != ".pdf":
            if page not in (None, 1):
                raise HTTPException(status_code=404, detail="页码超出范围")
            data = source.read_bytes()
            matched = hashlib.sha256(data).hexdigest() == anchor.image_sha256
            image = pymupdf.Pixmap(data)
            if image.colorspace and image.colorspace.n > 3:
                image = pymupdf.Pixmap(pymupdf.csRGB, image)
            return Response(image.tobytes("png"), media_type="image/png", headers={
                "X-Page": "1", "X-Page-Count": "1", "X-Highlights": str(int(matched)),
            })
        with pymupdf.open(source) as doc:
            page_count = len(doc)
            page_no = page if page is not None else (anchor.page or 1)
            if not 1 <= page_no <= page_count:
                raise HTTPException(status_code=404, detail="页码超出范围")
            view = doc[page_no - 1]
            highlights = _highlight(view, anchor) if page_no == (anchor.page or 1) else 0
            scale = min(1.9, 1600 / max(view.rect.width, view.rect.height))
            image = view.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")
        return Response(image, media_type="image/png", headers={
            "X-Page": str(page_no), "X-Page-Count": str(page_count), "X-Highlights": str(highlights),
        })

    @app.post("/api/assets/{kind}/{key}/review")
    def submit(kind: str, key: str, submission: ReviewSubmission, reviewer: Reviewer | None = Depends(identity)):
        reviewer = require_reviewer(reviewer)
        asset, _ = pick(kind, key)
        if not can_review(asset, reviewer):
            raise HTTPException(status_code=409, detail="该版本已审核或已离开待审队列")
        tag = reviewer.reviewer_id, kind, key
        with lock:
            ticket = tickets.get(tag)
            elapsed = monotonic() - ticket.opened_at if ticket else 0
            if (not ticket or ticket.value != submission.ticket or ticket.revision != asset_digest(asset)
                    or elapsed > _TICKET_SECONDS):
                raise HTTPException(status_code=409, detail="审阅票据已过期或内容已更新，请重新打开卡片")
            row = {
                "asset_type": kind, "asset_id": key, "asset_revision_sha256": ticket.revision,
                "expected_cycle_start": str(ticket.cycle_start),
                "reviewer_id": reviewer.reviewer_id, "reviewer_role": reviewer.role,
                "decision": submission.decision, "review_comment": submission.comment.strip(),
                "review_duration_sec": str(int(elapsed)), "modified_content": (
                    canonical(submission.modified_content) if submission.modified_content is not None else ""
                ),
            }
            try:
                apply_review_rows(directory, [row])
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from None
            del tickets[tag]
        return {"saved": True}

    @app.post("/api/assets/{kind}/{key}/arbitration")
    def arbitration(kind: str, key: str, submission: ArbitrationSubmission,
                    reviewer: Reviewer | None = Depends(identity)):
        reviewer = require_arbitrator(reviewer)
        row = {
            "asset_type": kind, "asset_id": key, "asset_revision_sha256": submission.revision,
            "expected_review_count": str(submission.review_count),
            "reviewer_id": reviewer.reviewer_id, "reviewer_role": reviewer.role,
            "decision": submission.decision, "review_comment": submission.reason.strip(),
        }
        if not row["review_comment"]:
            raise HTTPException(status_code=422, detail="仲裁须填写原因")
        try:
            record_arbitration(directory, row)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        return {"saved": True}

    return app
