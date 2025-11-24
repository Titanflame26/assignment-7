"""
agent_executor.py
------------------
Creates a LangChain AgentExecutor with tool calling support
using the Ollama LLM and LangGraph memory backend.
"""

import logging

# Correct imports for LangChain 1.0.7
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.llms import Ollama

# Replace broken memory with LangGraph memory
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.tools import weather_lookup, news_lookup, semantic_search

logger = logging.getLogger(__name__)

# Global memory store (conversation persists across requests)
memory_saver = InMemorySaver()


def build_agent(session_id: str = "default"):
    """
    Build a LangChain tool-calling agent using LangGraph's
    InMemorySaver for conversation memory.
    """

    llm = Ollama(
        model="llama3",
        base_url="http://localhost:11434",
    )

    tools = [weather_lookup, news_lookup, semantic_search]

    system_prompt = """
You are an intelligent assistant with access to tools.
Use tools ONLY when required. Think step-by-step.
Always provide clear, helpful answers.
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
        ("ai", "{agent_scratchpad}")
    ])

    # Create tool-calling agent
    agent = create_tool_calling_agent(
        llm=llm,
        tools=tools,
        prompt=prompt
    )

    # Use LangGraph memory instead of broken LC memory classes
    memory = memory_saver.memory(session_id=session_id)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=True
    )
