"""Run: python evals.py   (calls Gemini; uses fixed test records, so no search APIs)"""
import re, sys
from typing import List
from pydantic import BaseModel
import agent

TOPIC = "Impact of generative AI on computer science students"
JUDGE_CASES = [  # (query, should it be accepted?) Label more of your own.
    ("generative AI effect on programming students learning outcomes", True),
    ("ChatGPT and academic integrity in computer science courses", True),
    ("AI code assistants and novice programmer skills", True),
    ("generative AI for crop disease detection", False),
    ("history of computer science departments in the 1970s", False),
    ("best laptops for computer science students", False),
]
PLANNER_TOPICS = [TOPIC, "Solar panel fault detection using deep learning", "Security of IoT devices in smart homes"]
# Made-up records, for testing only
RECORDS = ["""- Authors: A. Rao | Title: Student use of generative AI in programming courses | Venue: Test Journal | Year: 2024 | DOI: test-1
- Authors: B. Khan | Title: Academic integrity policies for AI tools | Venue: Test Conference | Year: 2025 | DOI: test-2
- Authors: C. Lee | Title: A survey of AI code assistants in education | Venue: Test Review | Year: 2023 | DOI: test-3"""]

class Grade(BaseModel):
    unsupported_claims: List[str]

def eval_judge():
    verdicts = {}
    for query, _ in JUDGE_CASES:  # one at a time, so scores match their query
        verdicts[query] = agent.judge_queries(TOPIC, [query]).verdicts[0].relevance_score >= 3
    wrong = [q for q, expected in JUDGE_CASES if verdicts[q] != expected]
    return 1 - len(wrong) / len(JUDGE_CASES), wrong

def eval_planner():
    failed = []
    for topic in PLANNER_TOPICS:
        queries = agent.planner_node({"topic": topic})["queries"]
        scores = [v.relevance_score for v in agent.judge_queries(topic, queries).verdicts]
        if len({q.lower() for q in queries}) != 3 or len(scores) != 3 or min(scores) < 3:
            failed.append(f"{topic}: {queries} {scores}")
    return 1 - len(failed) / len(PLANNER_TOPICS), failed

def eval_report():
    body = agent.synthesizer_node({"topic": TOPIC, "findings": RECORDS})["final_report"]
    tags = re.findall(r"\[(P\d+)\]", body)
    grade = agent.llm.with_structured_output(Grade).invoke(
        "List every statement in the review about what a paper found or did that the records "
        f"(bibliographic details only) do not support.\nRecords:\n{RECORDS[0]}\nReview:\n{body}")
    checks = {
        "has all sections": all(h in body for h in ("Introduction", "Thematic Review", "Research Gaps")),
        "citations exist": bool(tags) and set(tags) <= set(agent.papers(RECORDS)),
        "all papers cited": set(tags) >= set(agent.papers(RECORDS)),
        "no hand-written numbers": not re.search(r"\[\d+\]", body),
        "no unsupported claims": not grade.unsupported_claims,
    }
    failed = [name for name, ok in checks.items() if not ok] + grade.unsupported_claims
    return sum(checks.values()) / len(checks), failed

if __name__ == "__main__":
    passed = True
    for name, fn, target in [("Query judge", eval_judge, 0.8), ("Planner", eval_planner, 1.0), ("Report", eval_report, 1.0)]:
        score, failed = fn()
        passed &= score >= target
        print(f"{name}: {score:.0%} (target {target:.0%})")
        for item in failed:
            print("   failed:", item)
    sys.exit(0 if passed else 1)