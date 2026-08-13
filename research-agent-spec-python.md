# Research Agent — Python + Streamlit Spec

Full rewrite in Python (was TS in the earlier draft) since Streamlit only runs Python. Same architecture: planner → parallel tools → aggregator → critic → (loop, max 2 rounds) → summarizer → Streamlit UI.

## 1. Shared state

```python
from dataclasses import dataclass, field
from typing import Optional, Literal

@dataclass
class SubQuery:
    id: str
    text: str
    tool: Literal["tavily", "arxiv", "maths_mcp"]

@dataclass
class ToolResult:
    sub_query_id: str
    tool: str
    round: int
    raw: dict
    source_url: Optional[str] = None

@dataclass
class Claim:
    claim: str
    sources: list[str]

@dataclass
class AggregatedDoc:
    claims: list[Claim]

@dataclass
class Gap:
    description: str
    related_tool: Optional[str] = None

@dataclass
class CriticVerdict:
    score: float                       # 0-1
    gaps: list[Gap]
    suggested_requery: Optional[str] = None

@dataclass
class RunState:
    topic: str
    round: int = 1
    sub_queries: list[SubQuery] = field(default_factory=list)
    results: list[ToolResult] = field(default_factory=list)   # append-only across rounds
    aggregated: Optional[AggregatedDoc] = None
    critic_verdict: Optional[CriticVerdict] = None
    final_answer: Optional[str] = None
```

## 2. Node contracts

Same responsibilities as before, just Python signatures:

```python
def planner(topic: str, prior_gaps: list[Gap] | None = None) -> list[SubQuery]: ...

async def run_tool(sub_query: SubQuery) -> ToolResult: ...   # tavily / arxiv / maths_mcp wrapper

def aggregate(results: list[ToolResult]) -> AggregatedDoc: ...   # dedupe + keep source mapping

def critic(aggregated: AggregatedDoc, topic: str) -> CriticVerdict: ...

def summarize(aggregated: AggregatedDoc, topic: str) -> str: ...
```

Same key decisions as the TS version:
- `results` accumulates across rounds — round 2 doesn't discard round 1.
- Round 2 planner call takes `prior_gaps` and only targets those, not the whole topic again.
- Run tools concurrently with `asyncio.gather(..., return_exceptions=True)` so one tool failing doesn't kill the round.

## 3. Loop logic

```python
import asyncio

MAX_ROUNDS = 2
PASS_THRESHOLD = 0.75

async def run_research(topic: str) -> RunState:
    state = RunState(topic=topic)

    while state.round <= MAX_ROUNDS:
        prior_gaps = state.critic_verdict.gaps if state.critic_verdict else None
        state.sub_queries = planner(topic, prior_gaps)

        results = await asyncio.gather(
            *[run_tool(sq) for sq in state.sub_queries],
            return_exceptions=True
        )
        state.results.extend(r for r in results if isinstance(r, ToolResult))

        state.aggregated = aggregate(state.results)
        state.critic_verdict = critic(state.aggregated, topic)

        if state.critic_verdict.score >= PASS_THRESHOLD or state.round == MAX_ROUNDS:
            break
        state.round += 1

    state.final_answer = summarize(state.aggregated, topic)
    return state
```

## 4. Streamlit app (`app.py`)

Streamlit can't easily `await` inside the main script thread, so wrap the async loop with `asyncio.run`. Use `st.status` to show round-by-round progress live — this doubles as your debug/eval view.

```python
import streamlit as st
import asyncio
from orchestrator import run_research

st.title("Research Agent")
topic = st.text_input("Topic")

if st.button("Research") and topic:
    with st.status("Researching...", expanded=True) as status:
        state = asyncio.run(run_research(topic))

        for r in range(1, state.round + 1):
            st.write(f"**Round {r}**")
            # optionally slice state.results/critic history per round if you log it that way

        st.write(f"Critic score: {state.critic_verdict.score:.2f}")
        if state.critic_verdict.gaps:
            st.write("Remaining gaps:", [g.description for g in state.critic_verdict.gaps])

        status.update(label="Done", state="complete")

    st.markdown("### Answer")
    st.write(state.final_answer)

    with st.expander("Sources"):
        for c in state.aggregated.claims:
            st.write(f"- {c.claim}  \n  *({', '.join(c.sources)})*")
```

## 5. File layout

```
app.py              # Streamlit entrypoint
orchestrator.py      # run_research loop
planner.py
aggregator.py
critic.py
summarizer.py
tools/
  tavily.py
  arxiv.py
  maths_mcp.py
types.py            # dataclasses above
```

## 6. Build order (unchanged)

1. `types.py` first.
2. One tool (tavily) working standalone.
3. `planner.py` in isolation — sanity-check its sub-queries.
4. Wire planner → tools → aggregator, inspect `aggregated.claims` by hand.
5. `critic.py` hardcoded to return `score=1.0, gaps=[]` — proves the pipeline end-to-end.
6. Real critic logic + loop.
7. `summarizer.py`.
8. `app.py` last — wrap the already-working backend, don't build UI and logic together.

## 7. Deploy

- Local: `streamlit run app.py`.
- Free hosting: push to GitHub, deploy via Streamlit Community Cloud (connects directly to the repo, no Docker/infra needed for a project this size).
- Put API keys (tavily, etc.) in `.streamlit/secrets.toml` locally, and in the Cloud dashboard's secrets manager when deployed — never commit them.
