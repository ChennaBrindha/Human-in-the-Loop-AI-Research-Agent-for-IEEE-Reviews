# IEEE Literature Review Assistant

A human-in-the-loop research agent (LangGraph + Streamlit + Gemini). It plans searches, collects paper details from OpenAlex and Crossref, and drafts an IEEE-style literature review.

## How it works
1. Gemini turns your topic into 3 search queries.
2. You edit, approve or regenerate them. Approved queries are checked for relevance.
3. Paper records are fetched and Gemini drafts the review.
4. You edit, revise or approve it, then download Markdown.

## Setup
```
pip install -r requirements.txt
```
Create `.env` (never commit it):
```
GOOGLE_API_KEY=...
OPENALEX_API_KEY=...
CONTACT_EMAIL=...
```
Run with `streamlit run app.py`. On Streamlit Community Cloud, add the same keys under Secrets.

## Evals
`python evals.py` scores the query judge, the planner and the report writer. It calls Gemini, so it uses quota.

## Files
- `app.py`: user interface
- `agent.py`: LangGraph workflow and paper search
- `evals.py`: evaluations

## Limitations
- The review is based on titles, authors and venues, not full papers. Verify every reference.
- Progress is held in memory and is lost on restart or page refresh.