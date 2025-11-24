import streamlit as st
import requests
import json
from datetime import datetime

API_BASE = "http://127.0.0.1:8000/api/v1"


# --------------------------------------------------------
# Helper functions
# --------------------------------------------------------

def api_post(endpoint, payload=None, files=None, params=None):
    try:
        url = f"{API_BASE}{endpoint}"
        response = requests.post(url, json=payload, files=files, params=params)
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def api_get(endpoint):
    try:
        url = f"{API_BASE}{endpoint}"
        return requests.get(url).json()
    except Exception as e:
        return {"error": str(e)}


def api_delete(endpoint):
    try:
        url = f"{API_BASE}{endpoint}"
        return requests.delete(url).json()
    except Exception as e:
        return {"error": str(e)}


# --------------------------------------------------------
# Streamlit Page Setup
# --------------------------------------------------------
st.set_page_config(
    page_title="RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📘 RAG-Based AI Assistant Dashboard")
st.write("Interact with your **RAG Engine**, **Conversational Agent**, and **Tool Router** using this UI.")


# Tabs
tabs = st.tabs(["📤 Upload Docs", "🔎 RAG Query", "💬 Chat", "📁 Manage Docs", "🤖 Agents"])


# =========================================================
# 📤 TAB 1 — Upload
# =========================================================
with tabs[0]:
    st.header("📤 Upload & Index Documents")

    uploaded = st.file_uploader("Upload PDF or TXT files", type=["pdf", "txt"])

    if uploaded:
        if st.button("Upload Document"):
            with st.spinner("Uploading & processing..."):
                files = {"file": (uploaded.name, uploaded.getvalue())}
                response = api_post("/upload", files=files)

            st.success("Uploaded Successfully!")
            st.json(response)


# =========================================================
# 🔎 TAB 2 — Query
# =========================================================
with tabs[1]:
    st.header("🔎 Ask Questions About Your Indexed Documents")

    query_text = st.text_input("Enter your question:")

    if st.button("Search"):
        if query_text.strip():
            with st.spinner("Running RAG Retrieval..."):
                res = api_post(
                    "/query",
                    params={"question": query_text}
                )

            if "error" in res:
                st.error(res["error"])
            else:
                st.subheader("📘 Answer")
                st.write(res["answer"])
                st.subheader("📚 Retrieved Chunks")
                for r in res.get("results", []):
                    st.code(r["text"])

        else:
            st.warning("Please enter a question.")


# =========================================================
# 💬 TAB 3 — Chat
# =========================================================
with tabs[2]:
    st.header("💬 Conversational RAG Assistant")

    if "session_id" not in st.session_state:
        st.session_state.session_id = datetime.now().strftime("%Y%m%d%H%M%S")

    st.write(f"Session ID: `{st.session_state.session_id}`")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_msg = st.text_input("You:")

    if st.button("Send"):
        if user_msg.strip():
            with st.spinner("Thinking..."):
                res = api_post(
                    "/chat",
                    params={
                        "session_id": st.session_state.session_id,
                        "message": user_msg
                    }
                )
            st.session_state.chat_history.append(("You", user_msg))
            st.session_state.chat_history.append(("Assistant", res.get("answer", "Error")))

    st.subheader("🧠 Conversation")
    for sender, msg in st.session_state.chat_history:
        if sender == "You":
            st.markdown(f"**🧑 You:** {msg}")
        else:
            st.markdown(f"**🤖 Assistant:** {msg}")


# =========================================================
# 📁 TAB 4 — Manage Docs
# =========================================================
with tabs[3]:
    st.header("📁 Manage Indexed Documents")

    docs = api_get("/documents")

    if "documents" in docs:
        for doc in docs["documents"]:
            col1, col2, col3 = st.columns([4, 2, 1])
            with col1:
                st.write(f"📄 **Doc ID:** {doc['doc_id']}")
                st.write(f"Chunks: {doc['chunks']} | Source: {doc['source']}")

            with col3:
                if st.button("🗑 Delete", key=doc['doc_id']):
                    res = api_delete(f"/documents/{doc['doc_id']}")
                    st.success(res.get("message", "Deleted"))
                    st.rerun()
    else:
        st.info("No indexed documents found.")


# =========================================================
# 🤖 TAB 5 — Agent Workflows
# =========================================================
with tabs[4]:
    st.header("🤖 Agent Workflows")

    agent_prompt = st.text_input("Enter your task/query for the agent:")
    agent_type = st.selectbox(
        "Select Agent Workflow",
        [
            "tool-agent (LangChain Tool Calling)",
            "tool-router (LangGraph Decision Agent)"
        ]
    )

    if st.button("Run Agent"):
        if agent_prompt.strip():
            with st.spinner("Running agent..."):
                workflow_name = "tool-agent" if agent_type.startswith("tool-agent") else "tool-router"
                res = api_post(
                    "/agents/run",
                    params={
                        "workflow_name": workflow_name,
                        "prompt": agent_prompt,
                        "session_id": st.session_state.session_id
                    }
                )

            st.subheader("🤖 Agent Result")
            st.json(res)
        else:
            st.warning("Please enter a prompt.")
