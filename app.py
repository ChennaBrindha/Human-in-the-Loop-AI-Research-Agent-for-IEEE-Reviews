import os, uuid
import streamlit as st
from langgraph.types import Command

try:
    for k in ("GOOGLE_API_KEY", "OPENALEX_API_KEY", "CONTACT_EMAIL"):
        if k in st.secrets:
            os.environ[k] = st.secrets[k]
except FileNotFoundError:
    pass
from agent import build_graph, render

@st.cache_resource
def get_graph():
    return build_graph()

def run(payload):
    try:
        with st.spinner("Working..."):
            graph.invoke(payload, config)
    except Exception as exc:
        st.error(f"Step failed: {exc}")
        st.stop()
    st.rerun()

graph = get_graph()
st.session_state.setdefault("thread", str(uuid.uuid4()))
config = {"configurable": {"thread_id": st.session_state.thread}}
st.title("IEEE literature review assistant")
if st.sidebar.button("Start over"):
    st.session_state.clear()
    st.rerun()

snap = graph.get_state(config)
values = snap.values
pending = [i.value for t in snap.tasks for i in t.interrupts]
for err in values.get("errors", []):
    st.warning(err)

if not values:
    topic = st.text_input("Research topic")
    if st.button("Plan research") and topic.strip():
        run({"topic": topic.strip()})
elif pending and pending[0]["type"] == "plan":
    for w in pending[0]["warnings"]:
        st.warning(w)
    # The key changes with the queries, so new ones replace the old text
    queries = "\n".join(pending[0]["queries"])
    text = st.text_area("Edit the search queries, one per line", queries, height=140, key=f"q-{queries}")
    if st.button("Approve and search", type="primary"):
        run(Command(resume={"queries": text.splitlines()}))
    if st.button("Generate new queries"):
        run(Command(resume={"regenerate": True}))
elif pending:
    body = pending[0]["draft"]
    st.markdown(render(body, values.get("findings", [])))
    with st.expander("Edit the text yourself"):
        draft = st.text_area("Report text ([P1] tags become numbered citations)", body, height=400, key=f"d-{body}")
    feedback = st.text_area("Or describe the changes you want")
    if st.button("Revise with AI") and feedback.strip():
        run(Command(resume={"draft": draft, "feedback": feedback}))
    if st.button("Approve", type="primary"):
        run(Command(resume={"approved": True, "draft": draft}))
    if st.button("Generate new queries"):
        run(Command(resume={"regenerate": True}))
else:
    final = render(values.get("final_report", ""), values.get("findings", []))
    save_markdown(values["topic"],final)
    st.markdown(final)
    st.download_button("Download Markdown", final, "literature_review.md")