import streamlit as st

from graph import app as rag_app
from graph import initial_state

st.set_page_config(page_title="Agentic RAG", page_icon="🤖")
st.title("🤖 Advanced Agentic RAG")
st.caption("LangGraph + Pinecone + free DuckDuckGo web fallback + Groq")

SOURCE_LABELS = {
    "private_kb": "📚 Private Knowledge Base (Pinecone)",
    "web_search": "🌐 Web Search (DuckDuckGo)",
    "direct": "💬 Direct answer",
    "insufficient_evidence": "⚠️ Insufficient evidence",
}

if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("source"):
            st.caption(f"Source: {msg['source']}")

question = st.chat_input("Ask about Agentic RAG, or anything else...")

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        final = {}
        with st.status("Agent is working...", expanded=True) as status:
            for update in rag_app.stream(initial_state(question), stream_mode="updates"):
                for node_name, output in update.items():
                    st.write(f"✅ {node_name}")
                    if output:
                        final.update(output)
            status.update(label="Done", state="complete", expanded=False)

        answer = final.get("answer", "No answer was produced.")
        source = SOURCE_LABELS.get(final.get("source_used", ""), "")
        st.markdown(answer)
        if source:
            st.caption(f"Source: {source}")

    st.session_state.history.append(
        {"role": "assistant", "content": answer, "source": source}
    )