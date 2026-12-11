from ddgs import DDGS
from typing import Literal

from config import get_llm, get_retriever
from state import AgentState, EvidenceGrade, RouteDecision

llm = get_llm()
router_llm = llm.with_structured_output(RouteDecision, method="json_mode")
grader_llm = llm.with_structured_output(EvidenceGrade, method="json_mode")

MAX_RETRIES = 1


# ---------- Node 1: Router ----------
def route_question(state: AgentState):
    question = state["question"]
    decision = router_llm.invoke(f'''
You are a router for an Agentic RAG assistant.

Route to "kb" if the user asks about:
- Agentic RAG
- LangGraph Agentic RAG workflow
- retrieval grading
- query rewriting
- RAG architecture
- retriever tools
- web fallback in RAG

Route to "direct" only for greetings, thanks, or very simple conversation.

Question:
{question}

Return your response as valid JSON.
Example:
{{"route": "kb"}}
''')
    print("[Router]", decision.route)
    return {"current_query": question, "source_used": decision.route}


def route_after_router(state: AgentState) -> Literal["retrieve_kb", "direct_answer"]:
    return "retrieve_kb" if state["source_used"] == "kb" else "direct_answer"


# ---------- Node 2: Retrieve from KB ----------
def retrieve_kb(state: AgentState):
    query = state["current_query"]
    docs = get_retriever().invoke(query)
    print(f"[KB Retriever] Query: {query} | Retrieved: {len(docs)} chunks")
    return {"kb_docs": docs}


# ---------- Node 3: Grade KB evidence ----------
def grade_kb_evidence(state: AgentState):
    question = state["question"]
    context = "\n\n".join(
        f"Source: {doc.metadata.get('source')}\n{doc.page_content}"
        for doc in state["kb_docs"]
    )
    grade = grader_llm.invoke(f'''
You are an evidence grader.

Question:
{question}

Private KB evidence:
{context}

Can this private KB evidence answer the question?
Return "good" if it can answer.
Return "weak" if it cannot answer or is incomplete.

Return your response as valid JSON.
Example:
{{"grade": "good"}}
''')
    print("[KB Grader]", grade.grade)
    return {"kb_grade": grade.grade}


def decide_after_kb_grade(state: AgentState) -> Literal["generate_from_kb", "search_web"]:
    return "generate_from_kb" if state["kb_grade"] == "good" else "search_web"


# ---------- Node 4: Web search (free, DuckDuckGo) ----------
def search_web(state: AgentState):
    query = state["current_query"]
    print(f"[Web Search] Query: {query}")

    try:
        results = DDGS().text(query, max_results=5)
    except Exception as e:
        print("[Web Search] Failed:", e)
        results = []

    lines = []
    for item in results:
        lines.append(
            f"Title: {item.get('title', '')}\n"
            f"URL: {item.get('href', '')}\n"
            f"Content: {item.get('body', '')}"
        )
    web_text = "\n\n".join(lines)

    print("[Web Search] Result characters:", len(web_text))
    return {"web_results": web_text, "source_used": "web"}


# ---------- Node 5: Grade web evidence ----------
def grade_web_evidence(state: AgentState):
    question = state["question"]
    web_results = state["web_results"]
    grade = grader_llm.invoke(f'''
You are an evidence grader.

Question:
{question}

Web search evidence:
{web_results}

Can this web evidence answer the question?
Return "good" if it can answer.
Return "weak" if it cannot answer or is incomplete.

Return your response as valid JSON.
Example:
{{"grade": "good"}}
''')
    print("[Web Grader]", grade.grade)
    return {"web_grade": grade.grade}


def decide_after_web_grade(
    state: AgentState,
) -> Literal["generate_from_web", "rewrite_query", "answer_insufficient"]:
    if state["web_grade"] == "good":
        return "generate_from_web"
    if state["retry_count"] < MAX_RETRIES:
        return "rewrite_query"
    return "answer_insufficient"


# ---------- Node 6: Rewrite query ----------
def rewrite_query(state: AgentState):
    question = state["question"]
    retry_count = state["retry_count"] + 1
    rewritten = llm.invoke(f'''
Rewrite the question for better retrieval and web search.

Rules:
- Preserve original intent.
- Make it specific and search-friendly.
- Do not answer.
- Return only the rewritten query.

Original question:
{question}
''').content.strip()
    print("[Rewriter]", rewritten)
    return {"current_query": rewritten, "retry_count": retry_count}


# ---------- Node 7: Generate from KB ----------
def generate_from_kb(state: AgentState):
    question = state["question"]
    context = "\n\n".join(
        f"[KB Source: {doc.metadata.get('source')}]\n{doc.page_content}"
        for doc in state["kb_docs"]
    )
    answer = llm.invoke(f'''
You are a technical instructor.

Answer using ONLY the private KB context.

Rules:
- Beginner-friendly explanation.
- Do not invent unsupported details.
- Mention that the answer is based on the private KB.
- Include source type: Private KB.

Question:
{question}

Private KB context:
{context}
''').content
    return {"answer": answer, "source_used": "private_kb"}


# ---------- Node 8: Generate from web ----------
def generate_from_web(state: AgentState):
    question = state["question"]
    web_context = state["web_results"]
    answer = llm.invoke(f'''
You are a technical instructor.

The private KB was insufficient, so web search was used.

Answer using ONLY the web search context.

Rules:
- Beginner-friendly explanation.
- Do not invent unsupported details.
- Mention that the answer is based on DuckDuckGo web search.
- Include source type: Web Search.
- If URLs are present in context, include the most useful URLs.

Question:
{question}

Web search context:
{web_context}
''').content
    return {"answer": answer, "source_used": "web_search"}


# ---------- Node 9: Direct answer ----------
def direct_answer(state: AgentState):
    answer = llm.invoke(f'''
Respond briefly and naturally.

Message:
{state["question"]}
''').content
    return {"answer": answer, "source_used": "direct"}


# ---------- Node 10: Insufficient evidence ----------
def answer_insufficient(state: AgentState):
    answer = (
        "I could not find enough reliable evidence in the private knowledge base "
        "or the web search results to answer this confidently. "
        "Please provide more specific documents or rephrase the question."
    )
    return {"answer": answer, "source_used": "insufficient_evidence"}