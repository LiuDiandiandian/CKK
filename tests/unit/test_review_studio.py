import hashlib

import pymupdf
import pytest
from fastapi.testclient import TestClient

from ckk.pack_loader import load_pack
from ckk.review_studio import Reviewer, create_app
from ckk.validator import validate_pack


@pytest.fixture
def studio_pack(record, write_pack):
    quote = "Proof reference on page one."
    record["status"] = "auto_validated"
    record["structured_logic"]["is_red_flag"] = True
    record["dual_expression"]["patient_layer"]["red_flag_prompts"] = ["测试提示"]
    record["source"]["anchor"].update(
        doc_file="sources/documents/fixture.pdf", page=1, span_end=len(quote),
        verbatim_quote=quote, quote_sha256=hashlib.sha256(quote.encode("utf-8")).hexdigest(),
    )
    pack = write_pack([record])
    source = pack / "sources/documents/fixture.pdf"
    source.parent.mkdir(parents=True)
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), quote)
        document.new_page().insert_text((72, 72), "Second page.")
        document.save(source)
    return pack, "/api/assets/entry/" + record["entry_id"]


def client_for(pack, reviewers=None):
    return TestClient(create_app(pack, reviewers), base_url="http://127.0.0.1")


def reviewer(name, *, arbitrator=False):
    return Reviewer(reviewer_id=name, role="obstetrician", token=f"synthetic-test-token-only-{name}",
                    arbitrator=arbitrator)


def bearer(account):
    return {"Authorization": f"Bearer {account.token}"}


def submit(client, path, account, decision, comment=""):
    headers = bearer(account)
    detail = client.get(path, headers=headers).json()
    return client.post(path + "/review", headers=headers, json={
        "ticket": detail["ticket"], "decision": decision, "comment": comment,
    })


def test_read_only_pdf_highlighting_and_navigation(studio_pack):
    pack, path = studio_pack
    with client_for(pack) as client:
        assert client.get("/").status_code == 200
        assert client.get("/ui/studio.js").status_code == 200
        assert client.get("/vendor/mermaid.js").headers["Content-Encoding"] == "gzip"
        assert client.get(path).json()["ticket"] is None
        first = client.get(path + "/page/0")
        assert first.content.startswith(b"\x89PNG")
        assert first.headers["X-Highlights"] == "1"
        second = client.get(path + "/page/0?page=2")
        assert second.headers["X-Page"] == second.headers["X-Page-Count"] == "2"
        assert second.headers["X-Highlights"] == "0"
        assert client.get(path + "/page/0?page=3").status_code == 404
        blocked = client.post(path + "/review", json={"ticket": "test", "decision": "approved"})
        assert blocked.status_code == 403
    assert not load_pack(pack).entries[0].governance.reviews


def test_independent_expert_approval_publishes_only_after_two_signatures(studio_pack):
    pack, path = studio_pack
    first, second = reviewer("first"), reviewer("second")
    with client_for(pack, [first, second]) as client:
        assert client.get("/api/assets").status_code == 401
        assert submit(client, path, first, "approved").status_code == 200
        assert load_pack(pack).entries[0].status == "first_reviewed"
        assert client.get("/api/assets", headers=bearer(first)).json()["pending"] == []
        detail = client.get(path, headers=bearer(second)).json()
        assert "status" not in detail["content"] and "governance" not in detail["content"]
        assert detail["arbitration"] is None
        wrong_ticket = client.post(path + "/review", headers=bearer(second),
                                   json={"ticket": "different-ticket", "decision": "approved"})
        assert wrong_ticket.status_code == 409
        assert submit(client, path, second, "approved").status_code == 200
    entry = load_pack(pack).entries[0]
    assert entry.status == "published"
    assert [item.reviewer_id for item in entry.governance.reviews] == ["first", "second"]
    assert all(item.review_duration_sec is not None for item in entry.governance.reviews)
    assert validate_pack(pack, strict=True).passed


def test_arbitration_reopens_rejected_asset_for_new_independent_reviews(studio_pack):
    pack, path = studio_pack
    first, second, chair = reviewer("first"), reviewer("second"), reviewer("chair", arbitrator=True)
    with client_for(pack, [first, second, chair]) as client:
        stale_ticket = client.get(path, headers=bearer(chair)).json()["ticket"]
        assert submit(client, path, first, "approved").status_code == 200
        assert submit(client, path, second, "rejected", "来源存在歧义").status_code == 200
        assert client.get(path, headers=bearer(first)).status_code == 404
        details = client.get(path, headers=bearer(chair)).json()
        assert details["arbitration"]["reasons"] == ["来源存在歧义"]
        data = {"revision": details["revision"], "review_count": details["arbitration"]["review_count"],
                "decision": "reopen_review", "reason": "已核对来源"}
        endpoint = path + "/arbitration"
        assert client.post(endpoint, headers=bearer(first), json=data).status_code == 403
        assert client.post(endpoint, headers=bearer(chair), json=data).status_code == 200
        assert load_pack(pack).entries[0].status == "draft"
        stale = client.post(path + "/review", headers=bearer(chair),
                            json={"ticket": stale_ticket, "decision": "approved"})
        assert stale.status_code == 409
        assert submit(client, path, second, "approved").status_code == 200
        assert load_pack(pack).entries[0].status == "first_reviewed"
        assert submit(client, path, first, "approved").status_code == 200
    entry = load_pack(pack).entries[0]
    assert entry.status == "published"
    assert entry.governance.arbitrations[0].reason == "已核对来源"
    assert validate_pack(pack, strict=True).passed


def test_machine_reviewer_cannot_be_registered(studio_pack):
    pack, _ = studio_pack
    account = reviewer("synthetic").model_copy(update={"role": "Machine-Reviewer"})
    with pytest.raises(ValueError, match="human roles"):
        client_for(pack, [account])
