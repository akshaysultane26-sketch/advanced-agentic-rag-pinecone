from langgraph.graph import END, START, StateGraph

from nodes import (
    answer_insufficient,
    decide_after_kb_grade,
    decide_after_web_grade,
    direct_answer,
    generate_from_kb,
    generate_from_web,
    grade_kb_evidence,
    grade_web_evidence,
    retrieve_kb,
    rewrite_query,
    route_after_router,
    route_question,
    search_web,
)
from state import AgentState

workflow = StateGraph(AgentState)

# Nodes
workflow.add_node("route_question", route_question)
workflow.add_node("retrieve_kb", retrieve_kb)
workflow.add_node("grade_kb_evidence", grade_kb_evidence)
workflow.add_node("search_web", search_web)
workflow.add_node("grade_web_evidence", grade_web_evidence)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("generate_from_kb", generate_from_kb)
workflow.add_node("generate_from_web", generate_from_web)
workflow.add_node("direct_answer", direct_answer)
workflow.add_node("answer_insufficient", answer_insufficient)

# Edges
workflow.add_edge(START, "route_question")

workflow.add_conditional_edges(
    "route_question",
    route_after_router,
    {"retrieve_kb": "retrieve_kb", "direct_answer": "direct_answer"},
)

workflow.add_edge("retrieve_kb", "grade_kb_evidence")

workflow.add_conditional_edges(
    "grade_kb_evidence",
    decide_after_kb_grade,
    {"generate_from_kb": "generate_from_kb", "search_web": "search_web"},
)

workflow.add_edge("search_web", "grade_web_evidence")

workflow.add_conditional_edges(
    "grade_web_evidence",
    decide_after_web_grade,
    {
        "generate_from_web": "generate_from_web",
        "rewrite_query": "rewrite_query",
        "answer_insufficient": "answer_insufficient",
    },
)

workflow.add_edge("rewrite_query", "retrieve_kb")
workflow.add_edge("generate_from_kb", END)
workflow.add_edge("generate_from_web", END)
workflow.add_edge("direct_answer", END)
workflow.add_edge("answer_insufficient", END)

app = workflow.compile()


def initial_state(question: str) -> dict:
    """Every run must start with retry_count = 0."""
    return {"question": question, "retry_count": 0}