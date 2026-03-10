# app.py
# Phase 1: Streamlit chat UI
# Run with: streamlit run app.py

import streamlit as st
from dotenv import load_dotenv
from agent.chatbot import create_chatbot, chat, get_history, clear_history

# Load .env file (OPENAI_API_KEY)
load_dotenv()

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
# Streamlit reruns the entire script on every interaction.
# st.session_state persists data across reruns — like a mini database.
# Interview tip: "I used session_state to keep the chain alive
# between reruns instead of re-instantiating it every message."
# ------------------------------------------------------------------
if "chain" not in st.session_state:
    st.session_state.chain = create_chatbot(
        model="gpt-4o-mini",
        temperature=0.7,
        memory_window=10,
    )

if "messages" not in st.session_state:
    st.session_state.messages = []   # list of {"role": ..., "content": ...}

# ------------------------------------------------------------------
# SIDEBAR — settings & controls
# ------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1,
                            help="Higher = more creative. Lower = more factual.")

    memory_window = st.slider("Memory window (turns)", 2, 20, 10,
                              help="How many past exchanges the bot remembers.")

    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"],
                         help="gpt-4o-mini is fast & cheap. gpt-4o is smarter.")

    if st.button("🔄 Apply Settings"):
        st.session_state.chain = create_chatbot(model, temperature, memory_window)
        st.session_state.messages = []
        st.success("Settings applied! Memory cleared.")

    st.divider()

    if st.button("🗑️ Clear Chat"):
        clear_history(st.session_state.chain)
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("**Memory stats**")
    history = get_history(st.session_state.chain)
    st.metric("Messages in memory", len(history))

    st.divider()
    st.markdown("""
    **Phase roadmap**
    - ✅ Phase 1: Chatbot + Memory
    - 🔜 Phase 2: Web Search Agent
    - 🔜 Phase 3: Multi-Tool ReAct Agent
    """)

# ------------------------------------------------------------------
# CHAT DISPLAY — render all past messages
# ------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ------------------------------------------------------------------
# CHAT INPUT — the main interaction
# ------------------------------------------------------------------
if user_input := st.chat_input("Ask me anything..."):

    # 1. Show user message immediately
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Get response from chain (memory is auto-updated inside)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = chat(st.session_state.chain, user_input)
        st.markdown(response)

    # 3. Save assistant response to display history
    st.session_state.messages.append({"role": "assistant", "content": response})