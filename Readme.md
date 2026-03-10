# 🤖 AI Research Assistant

A production-style AI assistant built in phases — starting with a memory-enabled chatbot and evolving into a full multi-tool ReAct research agent using LangGraph.

> **Built as part of an AI Engineer interview portfolio.**

---

## 🗺️ Project Phases

| Phase | Feature | Status |
|-------|---------|--------|
| 1 | Conversational chatbot with sliding-window memory | ✅ Complete |
| 2 | Web search tool integration (Tavily) | 🔜 Next |
| 3 | Multi-tool ReAct Agent with LangGraph | 🔜 Planned |

---

## 🚀 Quick Start

### 1. Clone & install
```bash
git clone https://github.com/YOUR_USERNAME/ai-research-agent.git
cd ai-research-agent
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Set up environment
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Run
```bash
streamlit run app.py
```

---

## 🏗️ Architecture

```
User (Streamlit UI)
       │
       ▼
  app.py  ──── st.session_state (keeps chain alive across reruns)
       │
       ▼
agent/chatbot.py
  ├── ChatOpenAI (LLM)
  ├── ConversationBufferWindowMemory (last 10 turns)
  ├── PromptTemplate (system prompt + history injection)
  └── ConversationChain (glues everything together)
       │
       ▼
  OpenAI API (gpt-4o-mini / gpt-4o)
```

---

## 🧠 Key Technical Decisions

### Memory: Why `ConversationBufferWindowMemory`?
- Keeps only the last `k` turns instead of the full history
- Prevents context window overflow on long conversations
- Cheap — no extra LLM calls needed (unlike SummaryMemory)
- The `k` value is tunable via the UI sidebar

### Model: Why `gpt-4o-mini` as default?
- ~20x cheaper than gpt-4o for development/testing
- Fast enough for real-time streaming
- Easy to swap to gpt-4o via the sidebar for complex tasks

### Factory function pattern
`create_chatbot()` returns a fully configured chain. This makes it trivial to:
- Run A/B tests with different models/temperatures
- Reinitialize with new settings without touching chain logic
- Write unit tests against the factory independently

---

## 📁 Project Structure

```
ai-research-agent/
├── .env.example          # Template for environment variables
├── .gitignore
├── requirements.txt
├── app.py                # Streamlit UI & session state management
└── agent/
    ├── __init__.py
    └── chatbot.py        # LLM chain, memory, prompt logic
```

---

## 🔜 Phase 2 Preview

Phase 2 will add:
- **Tavily web search tool** — real-time internet access
- **LangGraph ReAct loop** — think → act → observe → repeat
- **Tool call visibility** in the UI — see what the agent is doing
- **Streaming tool outputs** — live progress display

---

## 🛠️ Tech Stack

- **LangChain** — LLM orchestration & memory management
- **OpenAI** — GPT-4o-mini / GPT-4o language models
- **Streamlit** — rapid UI for demos
- **python-dotenv** — environment variable management

---

## 📝 License

MIT