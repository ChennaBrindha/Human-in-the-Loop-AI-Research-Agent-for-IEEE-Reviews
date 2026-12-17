import os, re, threading, time
from typing import Annotated, List, TypedDict
import requests
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send, interrupt
from pydantic import BaseModel, Field

load_dotenv()
llm = init_chat_model(model="gemini-3.5-flash-lite", model_provider="google_genai", temperature=0)

class ResearchQuery(BaseModel):
    queries: List[str] = Field(description="3 distinct web search queries to investigate the topic")

class QueryVerdict(BaseModel):
    query: str
    reasoning: str
    relevance_score: int = Field(description="1 (unrelated) to 5 (directly relevant)")

class PlanEvaluation(BaseModel):
    verdicts: List[QueryVerdict]

class WorkerQuery(TypedDict):
    query: str

def collect(old, new):
    return [] if new is None else old + new  # None clears the list

class State(TypedDict, total=False):
    topic: str
    queries: List[str]
    plan_status: str
    warnings: List[str]
    findings: Annotated[List[str], collect]
    final_report: str
    errors: Annotated[List[str], collect]
    report_approved: bool

def _text(msg) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)

def _ask(system: str, user: str) -> str:
    return _text(llm.invoke([SystemMessage(content=system), HumanMessage(content=user)]))

def planner_node(state: State):
    result = llm.with_structured_output(ResearchQuery).invoke([
        SystemMessage(content="Break the user's topic into 3 specific academic search queries"),
        HumanMessage(content=state["topic"] + (f"\nGive different queries from these: {state['queries']}" if state.get("queries") else ""))])
    return {"queries": result.queries[:3], "warnings": [], "findings": None, "errors": None}

def judge_queries(topic: str, queries: List[str]) -> PlanEvaluation:
    return llm.with_structured_output(PlanEvaluation).invoke([
        SystemMessage(content="Score each query's relevance to the topic from 1 to 5. Penalise unprompted assumptions and tangents."),
        HumanMessage(content=f"Topic: {topic}\nQueries: {queries}")])

def review_plan_node(state: State):
    decision = interrupt({"type": "plan", "queries": state["queries"], "warnings": state.get("warnings", [])})
    if decision.get("regenerate"):
        return {"plan_status": "regenerate"}
    queries = [q.strip() for q in decision.get("queries", state["queries"]) if q.strip()]
    if not queries:
        return {"plan_status": "retry", "warnings": ["Provide at least one query."]}
    result = judge_queries(state["topic"], queries)
    bad = [f"'{v.query}' ({v.relevance_score}/5): {v.reasoning}" for v in result.verdicts if v.relevance_score < 3]
    return {"queries": queries, "warnings": bad, "plan_status": "retry" if bad else "approved"}

def route_plan(state: State):
    if state["plan_status"] == "approved":
        return [Send("research_worker", {"query": q}) for q in state["queries"]]
    return "planner" if state["plan_status"] == "regenerate" else "review_plan"

def _authors(names):
    return (", ".join(names[:3]) or "Unknown") + (" et al." if len(names) > 3 else "")

def fetch_openalex(query: str) -> list:
    key = os.getenv("OPENALEX_API_KEY")
    resp = requests.get("https://api.openalex.org/works", timeout=20,
        headers={"Authorization": f"Bearer {key}"} if key else {},
        params={"search": query, "filter": "is_oa:true,publication_year:>2020", "per_page": 3,
                "select": "display_name,publication_year,cited_by_count,doi,authorships,primary_location,open_access"})
    resp.raise_for_status()
    out = []
    for w in resp.json().get("results", []):
        names = [(a.get("author") or {}).get("display_name") or "" for a in w.get("authorships") or []]
        venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or "Unknown venue"
        out.append(f"- Authors: {_authors(names)} | Title: {w.get('display_name')} | Venue: {venue} | "
                   f"Year: {w.get('publication_year')} | Citations: {w.get('cited_by_count')} | "
                   f"DOI: {w.get('doi')} | OA: {(w.get('open_access') or {}).get('oa_url')}")
    return out

_crossref_lock = threading.Lock()

def _crossref_get(params):
    email = os.getenv("CONTACT_EMAIL")
    if email:
        params["mailto"] = email
    with _crossref_lock:
        for attempt in range(4):
            time.sleep(1.1 * 2 ** attempt)
            resp = requests.get("https://api.crossref.org/works", params=params, timeout=20)
            if resp.status_code != 429:
                break
    return resp

def fetch_crossref(query: str) -> list:
    resp = _crossref_get({
        "query.bibliographic": query, "rows": 2,
        "filter": "type:journal-article,from-pub-date:2021-01-01",
        "select": "DOI,title,published,container-title,author"})
    resp.raise_for_status()
    out = []
    for i in resp.json().get("message", {}).get("items", []):
        names = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in i.get("author") or []]
        year = ((i.get("published") or {}).get("date-parts") or [[""]])[0][0]
        out.append(f"- Authors: {_authors(names)} | Title: {(i.get('title') or ['Untitled'])[0]} | "
                   f"Venue: {(i.get('container-title') or ['Unknown venue'])[0]} | Year: {year} | "
                   f"DOI: https://doi.org/{i.get('DOI')}")
    return out

def research_worker(state: WorkerQuery):
    hits, errors = [], []
    for fn in (fetch_openalex, fetch_crossref):
        try:
            hits += fn(state["query"])
        except Exception as exc:
            errors.append(f"{fn.__name__}: {exc}")
    # Records go through as fetched, so no LLM can alter the metadata
    notes = [f"### Query: {state['query']}\n" + "\n".join(hits)] if hits else []
    return {"findings": notes, "errors": errors}

IEEE_PROMPT = """Write an undergraduate engineering literature review in IEEE style using ONLY the records below.
Sections: I. Introduction, II. Thematic Review of Prior Work, III. Open Research Gaps.
You only have bibliographic records, not the papers, so never state findings that the records do not show.
Cite with the record tag, one per bracket, such as [P2] [P5]. Do not write a References section."""

def papers(findings):
    seen = {}
    for line in "\n".join(findings).splitlines():
        if line.startswith("- "):
            seen.setdefault(line.split("Title: ")[-1].split(" | ")[0].lower(), line[2:])
    return {f"P{n}": rec for n, rec in enumerate(seen.values(), 1)}

def render(body, findings):
    records, order = papers(findings), []
    def number(m):
        if m[1] not in records:
            return "[citation missing]"
        if m[1] not in order:
            order.append(m[1])
        return f"[{order.index(m[1]) + 1}]"
    text = re.sub(r"\[(P\d+)\]", number, body)
    refs = []
    for n, tag in enumerate(order, 1):
        f = dict(p.split(": ", 1) for p in records[tag].split(" | ") if ": " in p)
        refs.append(f'[{n}] {f.get("Authors")}, "{f.get("Title")}," {f.get("Venue")}, {f.get("Year")}, doi: {f.get("DOI")}')
    return text + "\n\n## References\n\n" + "\n\n".join(refs) if refs else text

def synthesizer_node(state: State):
    notes = "\n".join(f"[{t}] {r}" for t, r in papers(state.get("findings", [])).items())
    if not notes:
        return {"final_report": "No papers were retrieved. Check the API keys and queries, then start again."}
    return {"final_report": _ask(IEEE_PROMPT, f"Topic: {state['topic']}\n\nRecords:\n{notes}")}

def review_report_node(state: State):
    decision = interrupt({"type": "report", "draft": state["final_report"]})
    if decision.get("regenerate"):
        return {"plan_status": "regenerate", "report_approved": False}
    draft = decision.get("draft", state["final_report"])
    if decision.get("approved"):
        return {"final_report": draft, "report_approved": True, "plan_status": "approved"}
    revised = _ask("Revise only what the feedback asks for. Keep the rest verbatim. Add nothing that is not in the records.",
        f"Feedback: {decision['feedback']}\n\nDraft:\n{draft}\n\nRecords:\n" + "\n".join(f"[{t}] {r}" for t, r in papers(state.get("findings", [])).items()))
    return {"final_report": revised, "report_approved": False}

def build_graph():
    b = StateGraph(State)
    for name, fn in [("planner", planner_node), ("review_plan", review_plan_node),
                     ("research_worker", research_worker), ("synthesizer", synthesizer_node),
                     ("review_report", review_report_node)]:
        b.add_node(name, fn)
    b.add_edge(START, "planner")
    b.add_edge("planner", "review_plan")
    b.add_conditional_edges("review_plan", route_plan, ["research_worker", "review_plan", "planner"])
    b.add_edge("research_worker", "synthesizer")
    b.add_edge("synthesizer", "review_report")
    b.add_conditional_edges("review_report",
        lambda s: END if s["report_approved"] else "planner" if s["plan_status"] == "regenerate" else "review_report",
        ["review_report", "planner", END])
    return b.compile(checkpointer=InMemorySaver())