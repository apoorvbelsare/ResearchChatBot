# agent/chatbot.py
# Phase 1: Conversational chatbot with memory
# This is the BRAIN of the app — handles all LLM logic

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


# ------------------------------------------------------------------
# SYSTEM PROMPT
# ------------------------------------------------------------------
SYSTEM_PROMPT = """You are an intelligent AI assistant with a friendly,
concise communication style. You remember the conversation history and
refer back to it naturally when relevant.

When answering:
- Be direct and clear
- If you don't know something, say so honestly
- Keep responses focused and avoid unnecessary filler"""


def create_chatbot(model: str = "llama3", temperature: float = 0.7, memory_window: int = 10):
    """
    Factory function that returns a configured LLM + prompt.

    Uses the MODERN LangChain approach (no deprecated chains):
    - ChatPromptTemplate with MessagesPlaceholder for history
    - Manual message list as memory (simple, transparent, interview-friendly)
    - LangChain Expression Language (LCEL) pipeline with | operator

    Interview tip: "I use LCEL pipes instead of legacy chains —
    it's the current LangChain standard and much easier to extend."
    """

    # 1. THE LLM — local Ollama, no API key needed
    llm = ChatOllama(
        model=model,
        temperature=temperature,
    )

    # 2. PROMPT — system message + sliding history + new user input
    # MessagesPlaceholder injects the full message list at runtime
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),  # past messages injected here
        ("human", "{input}"),
    ])

    # 3. CHAIN — LCEL pipe: prompt → llm
    # Interview tip: "The | operator is LangChain Expression Language.
    # Each component is a Runnable — composable, streamable, and easy to test."
    chain = prompt | llm

    return chain, memory_window


def chat(chain, history: list, user_message: str, memory_window: int = 10) -> tuple[str, list]:
    """
    Send a message, get a response, and return updated history.

    Memory is a plain Python list of LangChain message objects.
    We manually trim it to `memory_window` turns (sliding window).

    Interview tip: "Explicit memory management is more transparent
    than LangChain's built-in memory classes — easier to debug,
    test, and extend to vector-store retrieval later."
    """
    # Invoke the chain with current history + new input
    response = chain.invoke({
        "history": history,
        "input": user_message,
    })

    # Append the new exchange to history
    history = history + [
        HumanMessage(content=user_message),
        AIMessage(content=response.content),
    ]

    # Trim to sliding window (1 turn = 1 human + 1 AI = 2 messages)
    max_messages = memory_window * 2
    if len(history) > max_messages:
        history = history[-max_messages:]

    return response.content, history


def get_history_as_dicts(history: list) -> list[dict]:
    """Convert LangChain message objects to plain dicts for the UI."""
    result = []
    for msg in history:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        result.append({"role": role, "content": msg.content})
    return result


def clear_history() -> list:
    """Return an empty history list — call this for 'New Chat'."""
    return []