"""FastAPI service: start an investigation, read it, and record the analyst's review.

    POST /investigations                 {"transaction_id": "..."} -> case file, awaiting review
    GET  /investigations/{id}            current state
    POST /investigations/{id}/review     approve or override -> closed

Run:
    uvicorn investigator.api:app
"""

import hmac
import json
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.responses import HTMLResponse
from fastapi.security import APIKeyHeader
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from mcp import Client
from pydantic import BaseModel, Field

from investigator import __version__, demo
from investigator.agent.case_file import Review
from investigator.agent.decision_log import DecisionLog
from investigator.agent.evidence import EvidenceGateway, stdio_client
from investigator.agent.graph import bind_model, build_graph
from investigator.agent.llm import build_chat_model, cost_usd
from investigator.config import Settings
from investigator.store import TRANSACTION_ID

REPO_URL = "https://github.com/Harikiran0702/riskshield-investigator"

API_DESCRIPTION = f"""
Investigates card payments that the riskshield-ml fraud model flagged for review.

You send a transaction ID. The service gathers the evidence (customer history, similar past
cases, the model's reasons, the merchant's record) and returns a case file with a
recommendation: BLOCK, ALLOW or ESCALATE. The case then waits for an analyst, who approves
or overrides it with `/review`. Nothing is blocked or allowed until that happens.

Each new investigation calls a paid model, so these endpoints need an access key. Click
**Authorize**, paste the key once, then use **Try it out** on any endpoint. All transactions
are synthetic; `TXN-0029993` is a good one to start with.

[Source code and eval results]({REPO_URL})
"""
API_KEY_HEADER = APIKeyHeader(
    name="X-API-Key", auto_error=False, description="Access key for the investigation endpoints"
)
LANDING_PAGE = (Path(__file__).parent / "landing.html").read_text(encoding="utf-8")
# Saved case files for the home page demo; "</" is escaped so the JSON can sit in a <script>.
DEMO_JSON = json.dumps(demo.load()).replace("</", "<\\/")


class InvestigationRequest(BaseModel):
    transaction_id: str = Field(pattern=TRANSACTION_ID.pattern, examples=["TXN-0029993"])


class Usage(BaseModel):
    agent_steps: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None


class InvestigationView(BaseModel):
    investigation_id: str
    transaction_id: str
    status: Literal["awaiting_review", "closed"]
    recommendation: str | None
    agent_recommendation: str | None
    guardrails: list[str]
    case_file: dict[str, Any] | None
    tools_called: list[str]
    tool_errors: dict[str, str]
    review: dict[str, Any] | None
    final_decision: str | None
    usage: Usage


def create_app(
    settings: Settings | None = None,
    *,
    model_factory: Callable[[Settings], Any] = build_chat_model,
    client_factory: Callable[[], AbstractAsyncContextManager[Client]] = stdio_client,
) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings.runtime_dir.mkdir(parents=True, exist_ok=True)
        async with AsyncExitStack() as stack:
            client = await stack.enter_async_context(client_factory())
            checkpointer = await stack.enter_async_context(
                AsyncSqliteSaver.from_conn_string(str(settings.runtime_dir / "checkpoints.sqlite"))
            )
            gateway = EvidenceGateway(client)
            await gateway.load_tools()
            model = bind_model(model_factory(settings), gateway)
            decision_log = DecisionLog(settings.runtime_dir / "decisions.sqlite")
            app.state.gateway = gateway
            app.state.decision_log = decision_log
            app.state.graph = build_graph(model, gateway, settings, decision_log, checkpointer)
            yield

    app = FastAPI(
        title="RiskShield Investigator",
        version=__version__,
        description=API_DESCRIPTION,
        lifespan=lifespan,
        openapi_tags=[
            {
                "name": "Investigations",
                "description": "Start a case, read it, and record the analyst's decision.",
            },
            {"name": "Service", "description": "Status checks."},
        ],
        swagger_ui_parameters={"defaultModelsExpandDepth": -1},
    )

    def require_key(x_api_key: str | None = Security(API_KEY_HEADER)) -> None:
        if settings.api_key and not hmac.compare_digest(x_api_key or "", settings.api_key):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    async def view(request: Request, investigation_id: str) -> InvestigationView:
        config = {"configurable": {"thread_id": investigation_id}}
        snapshot = await request.app.state.graph.aget_state(config)
        values = snapshot.values
        if not values:
            raise HTTPException(status_code=404, detail="Unknown investigation")
        return InvestigationView(
            investigation_id=investigation_id,
            transaction_id=values["transaction_id"],
            status="awaiting_review" if "human_review" in snapshot.next else "closed",
            recommendation=values.get("recommendation"),
            agent_recommendation=values.get("agent_recommendation"),
            guardrails=values.get("guardrails", []),
            case_file=values.get("case_file"),
            tools_called=values.get("tools_called", []),
            tool_errors={k: v for k, v in values.get("tool_errors", {}).items() if v},
            review=values.get("review"),
            final_decision=values.get("final_decision"),
            usage=Usage(
                agent_steps=values.get("steps", 0),
                input_tokens=values.get("input_tokens", 0),
                output_tokens=values.get("output_tokens", 0),
                cost_usd=cost_usd(
                    settings, values.get("input_tokens", 0), values.get("output_tokens", 0)
                ),
            ),
        )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def home(request: Request) -> str:
        return (
            LANDING_PAGE.replace("{repo}", REPO_URL)
            .replace("{model}", settings.llm_model)
            .replace("{version}", __version__)
            .replace("{base}", str(request.base_url).rstrip("/"))
            .replace("{demo_json}", DEMO_JSON)
        )

    @app.get("/health", tags=["Service"], summary="Check the service is up")
    async def health() -> dict[str, str]:
        return {"status": "ok", "model": settings.llm_model, "version": __version__}

    @app.post(
        "/investigations",
        dependencies=[Depends(require_key)],
        status_code=201,
        tags=["Investigations"],
        summary="Investigate a flagged payment",
        responses={
            401: {"description": "Missing or wrong access key"},
            404: {"description": "No such transaction"},
        },
    )
    async def start(body: InvestigationRequest, request: Request) -> InvestigationView:
        """Gathers the evidence and writes the case file. Takes about 15 seconds. The case
        comes back with status `awaiting_review` until an analyst decides."""
        # Check the transaction exists before spending any model tokens on it.
        probe = await request.app.state.gateway.call(
            "explain_score", {"transaction_id": body.transaction_id}
        )
        if not probe.ok and "Unknown transaction_id" in probe.content["error"]:
            raise HTTPException(status_code=404, detail="Unknown transaction_id")
        investigation_id = str(uuid.uuid4())
        config = {
            "configurable": {"thread_id": investigation_id},
            "run_name": "investigation",
            "metadata": {"transaction_id": body.transaction_id},
        }
        await request.app.state.graph.ainvoke({"transaction_id": body.transaction_id}, config)
        return await view(request, investigation_id)

    @app.get(
        "/investigations/{investigation_id}",
        dependencies=[Depends(require_key)],
        tags=["Investigations"],
        summary="Get a case and its current status",
        responses={404: {"description": "No such investigation"}},
    )
    async def get(investigation_id: str, request: Request) -> InvestigationView:
        return await view(request, investigation_id)

    @app.post(
        "/investigations/{investigation_id}/review",
        dependencies=[Depends(require_key)],
        tags=["Investigations"],
        summary="Approve or override the recommendation",
        responses={409: {"description": "The case was already reviewed"}},
    )
    async def review(investigation_id: str, body: Review, request: Request) -> InvestigationView:
        """Records the analyst's decision and closes the case. To override, set `action` to
        `override`, give the `final_decision` and say why in `note`."""
        current = await view(request, investigation_id)
        if current.status != "awaiting_review":
            raise HTTPException(status_code=409, detail="Investigation is already closed")
        config = {"configurable": {"thread_id": investigation_id}}
        await request.app.state.graph.ainvoke(Command(resume=body.model_dump()), config)
        return await view(request, investigation_id)

    return app


def __getattr__(name: str) -> Any:
    # `uvicorn investigator.api:app` builds the app on first access, so importing this
    # module (e.g. in tests) needs no API key or MCP subprocess.
    if name == "app":
        return create_app()
    raise AttributeError(name)
