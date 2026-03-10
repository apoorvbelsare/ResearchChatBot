# agent/chatbot.py
# Phase 1: Conversational chatbot with memory
# This is the BRAIN of the app — handles all LLM logic

from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferWindowMemory
from langchain.chains import ConversationChain
from langchain.prompts import PromptTemplate
import os


# ------------------------------------------------------------------
# SYSTEM PROMPT
# This defines the chatbot's personality and behaviour.
# In interviews: "I separated the prompt from the logic so it's easy
# to swap personalities or do A/B testing without touching code."
# ------------------------------------------------------------------
SYSTEM_PROMPT = """You are an intelligent AI assistant with a friendly, 
concise communication style. You remember the conversation history and 
refer back to it naturally when relevant.

When answering:
- Be direct and clear
- If you don't know something, say so honestly
- Keep responses focused and avoid unnecessary filler

Current conversation:
{history}
Human: {input}
AI:"""


def create_chatbot(model: str = "gpt-4o-mini", temperature: float = 0.7, memory_window: int = 10):
    """
    Factory function that builds and returns a conversation chain.

    Args:
        model:          Which OpenAI model to use. gpt-4o-mini is cheap & fast.
        temperature:    0 = deterministic, 1 = creative. 0.7 is a good balance.
        memory_window:  How many past exchanges to keep in context (saves tokens).

    Returns:
        A LangChain ConversationChain ready to invoke.

    Interview tip: "I used a factory function so the caller can easily
    swap models or tune temperature without touching the chain logic."
    """

    # 1. THE LLM — wrapper around OpenAI's chat endpoint
    llm = ChatOpenAI(
        model=model,
        temperature=temperature,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        streaming=True,          # enables token-by-token streaming in the UI
    )

    # 2. MEMORY — stores the last N exchanges (sliding window)
    # ConversationBufferWindowMemory keeps only the last `k` turns.
    # This prevents the context window from blowing up on long chats.
    # Interview tip: Know the 4 memory types:
    #   BufferMemory         → stores ALL history (gets expensive)
    #   BufferWindowMemory   → last k turns only (what we use)
    #   SummaryMemory        → LLM summarises old turns (great for long sessions)
    #   VectorStoreMemory    → semantic retrieval of past turns (advanced RAG)
    memory = ConversationBufferWindowMemory(
        k=memory_window,
        human_prefix="Human",
        ai_prefix="AI",
    )

    # 3. PROMPT TEMPLATE — injects {history} and {input} at runtime
    prompt = PromptTemplate(
        input_variables=["history", "input"],
        template=SYSTEM_PROMPT,
    )

    # 4. CHAIN — glues LLM + memory + prompt together
    chain = ConversationChain(
        llm=llm,
        memory=memory,
        prompt=prompt,
        verbose=False,   # set True to see full LangChain debug logs
    )

    return chain


def chat(chain: ConversationChain, user_message: str) -> str:
    """
    Send a message to the chain and get a response.
    Memory is updated automatically by LangChain after each call.
    """
    response = chain.invoke({"input": user_message})
    return response["response"]


def get_history(chain: ConversationChain) -> list[dict]:
    """
    Extract conversation history as a clean list of dicts.
    Useful for displaying chat history in the UI.
    """
    messages = chain.memory.chat_memory.messages
    history = []
    for msg in messages:
        role = "user" if msg.__class__.__name__ == "HumanMessage" else "assistant"
        history.append({"role": role, "content": msg.content})
    return history


def clear_history(chain: ConversationChain) -> None:
    """Wipe memory — useful for 'New Chat' button in the UI."""
    chain.memory.clear()