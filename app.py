import streamlit as st
from utils import extract_text_from_pdf, chunk_text
from rag_pipeline import RAG
from agents import answer_agent, summary_agent, section_summary_agent, rewrite_question

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="RAG Research Assistant")

# ---------------- UI STYLE ----------------
st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #eef2ff, #f8fafc); }
h1 { color: #1e3a8a; text-align: center; }
.stButton>button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
}
.answer-box {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    border-left: 5px solid #2563eb;
    margin-top: 10px;
}
.context-box {
    background-color: #f1f5f9;
    padding: 10px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.title("📄 RAG Research Paper Assistant")

# ---------------- SESSION ----------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

rag = RAG()

uploaded_file = st.file_uploader("Upload Research Paper (PDF)", type="pdf")

# ---------------- CONFIDENCE ----------------
def compute_confidence(scores, answer):
    if len(scores) == 0:
        return 0

    avg = sum(scores) / len(scores)

    if "not found" in answer.lower():
        return 30

    return int(min(95, max(40, avg * 100)))

# ---------------- MAIN ----------------
if uploaded_file:
    with st.spinner("Processing PDF..."):
        text = extract_text_from_pdf(uploaded_file)
        chunks = chunk_text(text)
        rag.create_index(chunks)

    st.success("✅ Document Ready!")

    option = st.radio("Choose Mode", ["Ask Question", "Summarize"])

    # ================= ASK =================
    if option == "Ask Question":
        query = st.text_input("Ask your question")

        if st.button("Get Answer"):

            # 🔹 MULTI-TURN REWRITE
            history = ""
            for chat in st.session_state.chat_history[-3:]:
                history += f"Q: {chat['q']}\nA: {chat['a']}\n"

            rewritten_query = rewrite_question(history, query)

            # 🔹 RETRIEVE CONTEXT
            chunks, scores, _ = rag.retrieve(rewritten_query)
            context = " ".join(chunks)

            # 🔹 GENERATE ANSWER
            answer = answer_agent(context, rewritten_query)
            confidence = compute_confidence(scores, answer)

            # 🔹 SAVE CHAT (original question)
            st.session_state.chat_history.append({
                "q": query,
                "a": answer
            })

            # 🔹 DISPLAY
            st.subheader("Answer:")
            st.markdown(f"<div class='answer-box'>{answer}</div>", unsafe_allow_html=True)

            st.progress(confidence / 100)
            st.write(f"Confidence: {confidence}%")

            # 🔹 OPTIONAL FEATURES
            if st.checkbox("Show Retrieved Context"):
                st.markdown(f"<div class='context-box'>{context}</div>", unsafe_allow_html=True)

            if st.checkbox("Show Section Summary"):
                section_summary = section_summary_agent(context)
                st.markdown(f"<div class='context-box'>{section_summary}</div>", unsafe_allow_html=True)

            # 🔹 OPTIONAL (for demo)
            st.caption(f"Rewritten Query: {rewritten_query}")

    # ================= SUMMARY =================
    elif option == "Summarize":
        if st.button("Generate Summary"):
            context = " ".join(rag.text_chunks[:10])
            summary = summary_agent(context)

            st.subheader("Summary:")
            st.markdown(f"<div class='answer-box'>{summary}</div>", unsafe_allow_html=True)

# ---------------- CHAT HISTORY ----------------
if st.session_state.chat_history:
    st.markdown("### 💬 Chat History")

    for chat in reversed(st.session_state.chat_history):
        st.markdown(f"<div class='context-box'><b>Q:</b> {chat['q']}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='answer-box'><b>A:</b> {chat['a']}</div>", unsafe_allow_html=True)

# ---------------- CLEAR CHAT ----------------
if st.button("🗑 Clear Chat"):
    st.session_state.chat_history = []