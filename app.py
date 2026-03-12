# app.py
# Phase 1: Streamlit chat UI — using modern LCEL LangChain approach
# Run with: streamlit run app.py

import streamlit as st
from agent.chatbot import create_chatbot, chat, get_history_as_dicts, clear_history

# ------------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------------
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 AI Assistant")
st.caption("Phase 1 — Conversational chatbot with memory · Phase 2 coming: Web Search Agent")

# ------------------------------------------------------------------
# SESSION STATE
# ------------------------------------------------------------------
if "chain" not in st.session_state:
    st.session_state.chain, st.session_state.memory_window = create_chatbot()

if "history" not in st.session_state:
    st.session_state.history = []       # LangChain message objects (real memory)

if "messages" not in st.session_state:
    st.session_state.messages = []      # dicts for UI display

# ------------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1,
                            help="Higher = more creative. Lower = more factual.")

    memory_window = st.slider("Memory window (turns)", 2, 20, 10,
                              help="How many past exchanges the bot remembers.")

    model = st.selectbox("Model", ["llama3", "llama3.1", "mistral", "phi3"],
                         help="Local Ollama models. Run 'ollama pull <model>' to download.")

    if st.button("🔄 Apply Settings"):
        st.session_state.chain, st.session_state.memory_window = create_chatbot(
            model, temperature, memory_window
        )
        st.session_state.history = []
        st.session_state.messages = []
        st.success("Settings applied! Memory cleared.")

    st.divider()

    if st.button("🗑️ Clear Chat"):
        st.session_state.history = clear_history()
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("**Memory stats**")
    turns = len(st.session_state.history) // 2
    st.metric("Turns in memory", f"{turns} / {st.session_state.memory_window}")

    st.divider()
    st.markdown("""
    **Phase roadmap**
    - ✅ Phase 1: Chatbot + Memory
    - 🔜 Phase 2: Web Search Agent
    - 🔜 Phase 3: Multi-Tool ReAct Agent
    """)

# ------------------------------------------------------------------
# CHAT DISPLAY
# ------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ------------------------------------------------------------------
# CHAT INPUT
# ------------------------------------------------------------------
if user_input := st.chat_input("Ask me anything..."):

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response, st.session_state.history = chat(
                st.session_state.chain,
                st.session_state.history,
                user_input,
                st.session_state.memory_window,
            )
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})