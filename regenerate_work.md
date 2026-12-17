Here's the code behind "Generate new queries", taken from the files I gave you. You don't need to add it again.

1. The button (app.py)

python
if st.button("Generate new queries"):
    run(Command(resume={"regenerate": True}))

This resumes the paused graph and tells it you want new queries.

2. The review step (agent.py, inside review_plan_node)

python
if decision.get("regenerate"):
    return {"plan_status": "regenerate"}

3. The routing (agent.py)

python
def route_plan(state: State):
    if state["plan_status"] == "approved":
        return [Send("research_worker", {"query": q}) for q in state["queries"]]
    return "planner" if state["plan_status"] == "regenerate" else "review_plan"

"planner" sends the flow back to step 1.

4. The second LLM call (agent.py)

python
def planner_node(state: State):
    result = llm.with_structured_output(ResearchQuery).invoke([   # LLM call
        SystemMessage(content="Break the user's topic into 3 specific academic search queries"),
        HumanMessage(content=state["topic"] + (f"\nGive different queries from these: {state['queries']}" if state.get("queries") else ""))])
    return {"queries": result.queries[:3], "warnings": [], "findings": None, "errors": None}

On the first run there are no old queries, so only the topic is sent. When you regenerate, the old ones are added so Gemini avoids repeating them. findings: None clears the earlier search results.

The flow is: button → review step → router → planner → Gemini → new queries on screen.