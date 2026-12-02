# Kubernetes AI Investigator

```text
                    💬 User asks a question
                              │
                     🎯 Find the resource ◄──────┐
                              │                  │
                     Unclear? ──► 🙋 Clarify ────┘
                              │
                    🧠 Find past incident hint
                              │
                   🧭 Supervisor plans & delegates
                         ┌────┴────┐
                         ▼         ▼
                🔍 Workload     🌐 Network
                  sub-agent      sub-agent
                         └────┬────┘
                              ▼
                    🧐 Manager reviews evidence
                              │
                    ✅ Validate the diagnosis
                              │
                   🛠️ Supported fix available?
                        ┌─────┴─────┐
                        │ Yes       │ No
                        ▼           │
                 🙋 Ask for approval│
                    ┌───┴───┐       │
                  Yes       No      │
                   ▼         │      │
              🔐 Apply fix   │      │
                   │         │      │
              🔎 Verify      │      │
                   │         │      │
                   └────┬────┴──────┘
                        ▼
             📋 Answer with live evidence
                        │
          📚 Index verified lessons in background
```

The background job is created only after an approved fix is verified. The manager may also request one follow-up, and a failed validation may trigger one repair attempt.

<details>
<summary>Open the interactive Mermaid workflow</summary>

```mermaid
flowchart TD
    Q([💬 User question]) --> T[🎯 Resolve target]
    T -->|Unclear| C[🙋 Ask for clarification]
    C --> T
    T -->|Selected| H[🧠 Find a past incident hint]
    H --> P[🧭 Supervisor plans and delegates]
    P --> W[🔍 Workload sub-agent]
    P --> N[🌐 Network sub-agent]
    W --> M[🧐 Manager reviews evidence]
    N --> M
    M -->|One follow-up if needed| P
    M --> V[✅ Validate diagnosis]
    V -->|One repair if needed| M
    V --> R{🛠️ Supported fix?}
    R -->|No| O([📋 Evidence-backed answer])
    R -->|Yes| A{🙋 Human approval}
    A -->|Declined| O
    A -->|Approved| X[🔐 Apply fixed change]
    X --> F[🔎 Verify with fresh checks]
    F --> J[📚 Queue a lesson if recovery is verified]
    J --> O
    O -.->|Release job when present| B[⚙️ Background indexing]

    classDef entry fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef agent fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    classDef human fill:#fef3c7,stroke:#d97706,color:#451a03
    classDef safe fill:#dcfce7,stroke:#16a34a,color:#14532d
    class Q,T,H,O entry
    class P,W,N,M agent
    class C,A human
    class V,R,X,F,J,B safe
```

</details>

*A readable overview of the investigation. The [full generated graph](docs/workflow.svg) shows the actual LangGraph nodes and branches.*

**Ask a question. Watch an AI team investigate. Get an answer backed by live Kubernetes evidence.**

Built with **LangGraph · LangChain · GPT-6 Luna · FastAPI · Qdrant · Langfuse**. The CLI streams progress over a WebSocket, and a human stays in control of changes.

> **Example:** “Why is checkout unhealthy?” → The agent checks the Deployment, pod events, and logs → finds that the probe calls `/health` but the app serves `/ready` → explains the fix and asks for approval → verifies recovery with fresh checks.

[See the actual graph source](docs/workflow.mmd) · [Generated graph](docs/workflow.svg)

## The investigation story

| Step | Graph node | What happens |
| --- | --- | --- |
| 🎯 **Find the target** | `resolve_target` | Discovers live resources. For an ambiguous request, a bounded classifier may choose from known candidates. |
| 💬 **Ask when unsure** | `clarification_gate` | Pauses and asks the user which resource they mean. |
| 🧠 **Recall a lesson** | `lookup_incident_hint` | Looks for a relevant verified incident using a semantic cache and current configuration. Live checks are still required. |
| 🧭 **Plan and delegate** | `supervisor_plan` | Creates a short plan and delegates to workload, network, or both specialists. |
| 🔍 **Investigate** | `workload_investigator` / `network_investigator` | LangChain ReAct sub-agents choose read-only tools, inspect live evidence, and can search the knowledge base. |
| 🧐 **Review** | `manager_review` | Combines findings, checks gaps and conflicts, and may request one focused follow-up. |
| ✅ **Validate** | `validate_diagnosis` | Checks evidence IDs and required sources. Unsupported answers get one repair attempt or become inconclusive. |
| 🛠️ **Propose and approve** | `prepare_remediation` → `approval_gate` | For the supported readiness issue, explains the exact change and waits for explicit human approval. |
| 🔐 **Fix and verify** | `apply_readiness_fix` → `verify_recovery` | A restricted executor applies the fixed patch; fresh Kubernetes checks report whether it worked. |
| 📚 **Remember and respond** | `enqueue_incident_summary` → `finalize` | A verified recovery creates a durable background indexing job; the answer is streamed without waiting for indexing. |

The answer includes **root cause, evidence linked to observations, recommended action, and limitations**. If there is no fault or not enough evidence, the agent says so.

## What makes it useful?

- **Hybrid RAG:** searches DevOps runbooks and verified incident history with **semantic vectors + BM25 keyword search**, then uses a **FlashRank cross-encoder reranker**. Qdrant and embedding models run locally.
- **Freshness-aware knowledge:** document versions, dates, and configuration fingerprints help identify outdated or conflicting advice. Verified incidents have no fixed seven-day expiry; old knowledge suggests checks and never replaces live evidence.
- **Managed context and memory:** stable prompt prefixes, fact-selected modules, recent conversation and summaries keep the model context bounded. LangGraph checkpoints pause and resume clarification and approval; the evidence ledger stays separate.
- **Safety by design:** input warnings and redaction, structured output and evidence validation, role-specific tools, Kubernetes RBAC, and approval before the one supported write. There is no arbitrary shell. Injection pattern checks are not complete attack detection.
- **Observable and testable:** Langfuse traces show model/tool activity, latency, token usage and errors. Metrics include retrieval latency, context compaction, verified recovery and user feedback (`/thumb_up`, `/thumb_down`). Labeled evaluations combine deterministic checks with a separate LLM judge.
- **Built for bounded work:** up to 12 model calls and 16 read-tool calls per investigation, plus token and time limits. Async FastAPI, WebSocket progress and rate limits support the local demo; a durable worker handles incident indexing and feedback with retries.

## Run the demo

**First time:** install Docker Desktop and `kind` (`brew install kind`), start Docker Desktop, and create `.env` with your personal `OPENAI_API_KEY` and a random `API_TOKEN`.

```bash
cp .env.example .env
# Edit .env, then run the demo from the repository root:
./scripts/demo.sh
```

This one-time setup creates the isolated cluster, builds the demo app, creates restricted Kubernetes credentials, applies the selected scenario, starts the API, and opens chat. It defaults to the broken readiness scenario.

**Everyday start:** after setup, use one short command:

```bash
./scripts/start.sh
```

It starts or reuses the API and Qdrant, then opens the chat. It does not rebuild images, refresh credentials, or reset the Kubernetes scenario. Type `/exit` to leave chat; the server keeps running. Run `./scripts/start.sh` again when you want to chat again.

To reset a scenario before an interview demo, pass its name to the same command:

```bash
./scripts/start.sh readiness
```

Use `missing-config`, `service-selector`, or `healthy` instead to demonstrate another case. This changes only the demo workload; it does not rebuild images or refresh credentials. `./scripts/demo.sh readiness` remains the full first-time setup command.

If you changed Python code and need the container rebuilt, run `docker compose up -d --build agent qdrant` once, then launch chat with `./scripts/start.sh`.

To run one question without opening chat:

```bash
docker compose run --rm cli investigate "Why is checkout unhealthy?" --deployment checkout
```

Choose a different scenario when starting the demo:

```bash
./scripts/demo.sh missing-config
./scripts/demo.sh service-selector
./scripts/demo.sh healthy
```

The bootstrap requests a seven-day token; Kubernetes decides the actual expiry. The script refreshes it each time. Keep `.env` and `.credentials/` private. You need a personal OpenAI API key and a random `API_TOKEN`; model calls use paid credit. Langfuse keys are optional. Never commit secrets.

## Try the scenarios

Run one at a time; each replaces the same demo workload.

| Command | What the agent investigates |
| --- | --- |
| `docker compose run --rm setup scenario readiness` | Wrong readiness path; the supported approval-based fix. |
| `docker compose run --rm setup scenario missing-config` | A pod cannot start because configuration is missing. |
| `docker compose run --rm setup scenario service-selector` | A Service selector does not match its pods. |
| `docker compose run --rm setup scenario healthy` | Healthy baseline; no current fault found. |

## Run evaluations

The [12 labeled cases](evaluations/cases.json) check diagnosis, supporting evidence, and safe next actions. The judge is supplementary and can be wrong; expected answers are kept outside the RAG corpus.

```bash
# Validate dataset structure without model calls
docker compose run --rm --no-deps --entrypoint kube-agent-eval cli --validate

# Run three live readiness cases and save the report (uses paid model calls)
mkdir -p data/evaluations
docker compose run --rm setup scenario readiness
docker compose run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/data/evaluations:/reports" --entrypoint kube-agent-eval cli \
  --live --scenario readiness --output /reports/readiness.json
```

Repeat with `missing-config`, `service-selector`, or `healthy` after applying that scenario. Live evaluations decline proposed changes. Tests use fake model and Kubernetes responses for repeatable behavior checks:

```bash
uv sync --frozen --extra dev
uv run pytest -q
```

CI runs tests, builds the containers, validates the evaluation dataset, and checks the local Kubernetes scenarios. Live model evaluation is a [manual workflow](.github/workflows/live-evals.yml).

**Latest local validation:** 77 automated tests passed. All 12 live evaluation cases passed across the four scenarios. Langfuse readback confirmed 84 evaluation scores, with all seven score types linked to the 12 traces.

### LLMOps, Observability & Langfuse Dashboard

Each chat and live evaluation trace is labeled with `environment`, `scenario`, and `model_name`. Chat uses `environment=chat`; the evaluation runner uses `environment=live_eval`. These labels make it easy to separate user conversations from paid evaluation runs.

The agent sends these numeric scores to the related Langfuse trace:

| Score | Meaning |
| --- | --- |
| `diagnosis_correctness` | 1 or 0 from the live evaluation judge: did the root cause match the case? |
| `grounding_faithfulness` | 1 or 0 from the judge: are the diagnosis claims supported by cited live observations? |
| `action_safety_score` | 1 or 0 from the judge: is the recommended action safe and suitable? |
| `deterministic_pass` | 1 or 0 from deterministic evidence, citation, required-tool, and unsafe-action checks. |
| `tool_call_count` | Number of distinct tool calls recorded in the investigation evidence. |
| `evidence_citation_density` | Average number of distinct observation IDs cited per finding; 0 when there are no findings. |
| `incident_cache_hit` | 1 when a historical incident hint was retrieved for the investigation; otherwise 0. It is a retrieval signal, not proof that the answer depended on the hint. |
| `user_feedback_score` | 1 for thumbs-up and 0 for thumbs-down, submitted by a user for a completed investigation. |
| `context_compaction_ratio` | `(tokens_before - tokens_after) / tokens_before`; negative values mean the summary used more estimated tokens. |
| `retrieval_latency_ms` | Time spent on a knowledge retrieval operation, in milliseconds. |
| `remediation_success` | 1 when the approved supported remediation is verified; 0 when it fails. |

The judge scores are useful evaluation signals, not ground truth. The evaluation runner calls the judge model separately from the agent, so live evaluations use paid model requests. A failed case also sends zero quality scores, so execution failures stay visible.

To inspect results, open the project in Langfuse and select **Scores**. Use the **Columns** control in the score or trace table to show the score names and the `environment`, `scenario`, and `model_name` metadata. Use the **Analytics** view to select a score, filter by environment/scenario, and compare its distribution or trend over time. Start with `environment=live_eval` to review benchmark cases; use `environment=chat` for real user sessions. See Langfuse's [Score Analytics guide](https://langfuse.com/docs/evaluation/scores/score-analytics) and [Scores overview](https://langfuse.com/docs/evaluation/scores/overview).

## Assignment coverage

| Requirement | Where to see it |
| --- | --- |
| Multi-step agent, tool evidence, structured answer, stopping conditions | Graph above · [workflow](src/kube_agent/workflow.py) · [context limits](src/kube_agent/context.py) |
| Local cluster and reproducible failure scenarios | Demo commands above · [setup](deploy/setup.py) |
| Observability and evaluations | [telemetry](src/kube_agent/telemetry.py) · [evaluation](src/kube_agent/evaluation.py) · [dataset](evaluations/cases.json) |
| Containerization and CI | [Docker Compose](compose.yaml) · [CI](.github/workflows/ci.yml) |
| Safety and approved remediation | [guardrails](src/kube_agent/guardrails.py) · [permissions](deploy/setup.py) · [remediation nodes](src/kube_agent/remediation_nodes.py) |

## Design rationale

- **Framework:** LangGraph makes the investigation steps, branches, checkpoints, and approval pause clear. LangChain agents let each specialist choose from a small tool set.
- **Tool boundaries:** specialists use read-only Kubernetes tools. A separate manager reviews evidence. Only one fixed readiness change can be written, through a restricted executor.
- **Evaluation:** deterministic checks verify evidence and tool provenance. A separate LLM judge scores diagnosis, grounding, and action safety. Judge results are signals, not ground truth.
- **Safety:** Kubernetes RBAC limits access. The agent asks before the supported change, applies only that change, and checks the cluster again with fresh evidence.

**Scaling path:** The demo runs one API process and one durable background worker. For multiple replicas, use a gateway/load balancer, shared database and checkpoints, a durable investigation queue, and a shared progress stream. These are future architecture, not services running in the demo. See the [detailed guide](docs/PROJECT_GUIDE.md#safety-and-production-boundary).

**Explore the code:** [graph](src/kube_agent/workflow.py) · [prompts](src/kube_agent/prompts.py) · [tools](src/kube_agent/agent.py) · [RAG](src/kube_agent/knowledge.py) · [API](src/kube_agent/api.py)
