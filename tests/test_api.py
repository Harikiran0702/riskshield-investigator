import pytest
from agent_helpers import ScriptedModel, gather, submit
from fastapi.testclient import TestClient
from mcp import Client

from investigator.api import create_app
from investigator.config import Settings
from investigator.mcp_server import build_server


def make_client(store, tmp_path, replies, **settings_kwargs) -> TestClient:
    settings = Settings(runtime_dir=tmp_path, **settings_kwargs)
    app = create_app(
        settings,
        model_factory=lambda _: ScriptedModel(replies),
        client_factory=lambda: Client(build_server(store, settings)),
    )
    return TestClient(app)


@pytest.fixture
def api(store, tmp_path, late_review_id):
    with make_client(store, tmp_path, [gather(late_review_id), submit("BLOCK", 0.85)]) as client:
        yield client


def test_health(api):
    assert api.get("/health").json()["status"] == "ok"


def test_home_page_links_docs_and_source(api):
    page = api.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert 'href="/docs"' in page.text and "github.com" in page.text
    assert "{" + "model}" not in page.text and "{" + "repo}" not in page.text
    assert "{" + "demo_json}" not in page.text and "{" + "base}" not in page.text
    assert "TXN-0029560" in page.text  # the demo cases are embedded
    assert api.get("/docs").status_code == 200


def test_full_review_flow(api, late_review_id, tmp_path):
    started = api.post("/investigations", json={"transaction_id": late_review_id})
    assert started.status_code == 201
    body = started.json()
    assert body["status"] == "awaiting_review"
    assert body["recommendation"] == "BLOCK"
    assert body["usage"] == {
        "agent_steps": 2,
        "input_tokens": 2000,
        "output_tokens": 200,
        "cost_usd": None,
    }
    case_id = body["investigation_id"]

    assert api.get(f"/investigations/{case_id}").json()["status"] == "awaiting_review"

    reviewed = api.post(
        f"/investigations/{case_id}/review", json={"analyst": "asha", "action": "approve"}
    )
    assert reviewed.status_code == 200
    assert reviewed.json()["status"] == "closed"
    assert reviewed.json()["final_decision"] == "BLOCK"

    again = api.post(
        f"/investigations/{case_id}/review", json={"analyst": "asha", "action": "approve"}
    )
    assert again.status_code == 409
    assert (tmp_path / "decisions.sqlite").exists()


def test_override_needs_a_note(api, late_review_id):
    case_id = api.post("/investigations", json={"transaction_id": late_review_id}).json()[
        "investigation_id"
    ]
    response = api.post(
        f"/investigations/{case_id}/review",
        json={"analyst": "asha", "action": "override", "final_decision": "ALLOW"},
    )
    assert response.status_code == 422
    assert api.get(f"/investigations/{case_id}").json()["status"] == "awaiting_review"


def test_escalated_case_needs_a_block_or_allow_before_it_closes(store, tmp_path, late_review_id):
    replies = [gather(late_review_id), submit("ESCALATE", 0.7)]
    with make_client(store, tmp_path, replies) as client:
        case_id = client.post("/investigations", json={"transaction_id": late_review_id}).json()[
            "investigation_id"
        ]
        approve = client.post(
            f"/investigations/{case_id}/review", json={"analyst": "asha", "action": "approve"}
        )
        assert approve.status_code == 422 and "BLOCK or ALLOW" in approve.json()["detail"]
        still_open = client.get(f"/investigations/{case_id}").json()
        assert still_open["status"] == "awaiting_review"

        escalate = client.post(
            f"/investigations/{case_id}/review",
            json={
                "analyst": "asha",
                "action": "override",
                "final_decision": "ESCALATE",
                "note": "Not sure.",
            },
        )
        assert escalate.status_code == 422

        decided = client.post(
            f"/investigations/{case_id}/review",
            json={
                "analyst": "asha",
                "action": "override",
                "final_decision": "ALLOW",
                "note": "Customer confirmed the purchase.",
            },
        ).json()
        assert decided["status"] == "closed" and decided["final_decision"] == "ALLOW"


def test_a_failed_run_is_interrupted_not_closed_and_resumes(store, tmp_path, late_review_id):
    def outage(_messages):
        raise RuntimeError("model API unavailable")

    # The first model call works, the second fails, the retry after resume works.
    replies = [gather(late_review_id), outage, submit("BLOCK", 0.85)]
    with make_client(store, tmp_path, replies) as client:
        started = client.post("/investigations", json={"transaction_id": late_review_id})
        assert started.status_code == 201
        body = started.json()
        case_id = body["investigation_id"]
        assert body["status"] == "interrupted" and "model API unavailable" in body["error"]
        assert len(body["tools_called"]) == 4  # evidence gathered before the failure is kept

        review = client.post(
            f"/investigations/{case_id}/review", json={"analyst": "asha", "action": "approve"}
        )
        assert review.status_code == 409

        resumed = client.post(f"/investigations/{case_id}/resume").json()
        assert resumed["status"] == "awaiting_review" and resumed["error"] is None
        assert len(resumed["tools_called"]) == 4  # the tools did not run again
        assert client.post(f"/investigations/{case_id}/resume").status_code == 409


def test_unknown_transaction_and_investigation(api):
    assert api.post("/investigations", json={"transaction_id": "TXN-NOPE"}).status_code == 404
    assert api.post("/investigations", json={"transaction_id": "bad id!"}).status_code == 422
    assert api.get("/investigations/nope").status_code == 404


def test_cost_per_case_when_prices_are_set(store, tmp_path, late_review_id):
    replies = [gather(late_review_id), submit()]
    with make_client(
        store, tmp_path, replies, llm_input_price_per_m=0.5, llm_output_price_per_m=3.0
    ) as client:
        body = client.post("/investigations", json={"transaction_id": late_review_id}).json()
    # 2,000 input tokens at $0.50/M + 200 output tokens at $3/M
    assert body["usage"]["cost_usd"] == pytest.approx(0.0016)


def test_api_key_required_when_configured(store, tmp_path, late_review_id):
    replies = [gather(late_review_id), submit()]
    with make_client(store, tmp_path, replies, api_key="secret") as client:
        payload = {"transaction_id": late_review_id}
        assert client.post("/investigations", json=payload).status_code == 401
        ok = client.post("/investigations", json=payload, headers={"X-API-Key": "secret"})
        assert ok.status_code == 201


def test_settings_read_model_from_env_file(monkeypatch, tmp_path):
    import investigator.config as config

    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY =test-key\nGEMINI_MODEL=gemini-test-model\n")
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("INVESTIGATOR_MODEL", raising=False)
    assert config.Settings.from_env().llm_model == "gemini-test-model"
    assert config.os.environ["GEMINI_API_KEY"] == "test-key"
    monkeypatch.delenv("GEMINI_MODEL")
    monkeypatch.delenv("GEMINI_API_KEY")


def test_demo_cases_match_the_saved_eval_results():
    from investigator import demo

    saved = demo.load()
    assert [c["transaction_id"] for c in saved] == demo.DEMO_IDS
    assert saved == demo.build()
    assert {c["recommendation"] for c in saved} == {"BLOCK", "ALLOW", "ESCALATE"}
