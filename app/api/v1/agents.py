"""
agents.py
---------
Agent-based endpoints:
- Weather Lookup Agent
- News Lookup Agent
- Custom LangGraph Agent Workflow Executor
"""

import logging
from fastapi import APIRouter, HTTPException, Query

from app.services.agent_services import weather_agent, news_agent, run_langgraph_agent
from app.models.schemas import AgentResponse


router = APIRouter(prefix="/agents", tags=["Agents"])
logger = logging.getLogger(__name__)


# ==========================================================
# 1. WEATHER AGENT ENDPOINT
# ==========================================================
@router.get("/weather", response_model=AgentResponse)
async def get_weather(city: str = Query(..., description="City name like 'London'")):
    """
    Agent retrieves real-time weather info.
    """
    try:
        logger.info(f"🌦 Weather Agent Query: {city}")
        result = weather_agent(city)

        return AgentResponse(
            agent="weather",
            query=city,
            result=result
        )

    except Exception as e:
        logger.exception("❌ Weather Agent Error")
        raise HTTPException(status_code=500, detail=str(e))


# ==========================================================
# 2. NEWS AGENT ENDPOINT
# ==========================================================
@router.get("/news", response_model=AgentResponse)
async def get_news(
    topic: str = Query(..., description="Topic like 'technology', 'sports', etc.")
):
    """
    Returns top news related to a given topic.
    """
    try:
        logger.info(f"📰 News Agent Query: {topic}")
        result = news_agent(topic)

        return AgentResponse(
            agent="news",
            query=topic,
            result=result
        )

    except Exception as e:
        logger.exception("❌ News Agent Error")
        raise HTTPException(status_code=500, detail=str(e))


# ==========================================================
# 3. GENERIC LANGGRAPH AGENT ENDPOINT
# ==========================================================
from app.agents.agent_executor import build_agent


@router.post("/run", response_model=AgentResponse)
async def run_agent(
    workflow_name: str = Query("tool-agent", description="Use 'tool-agent' for LangChain AgentExecutor"),
    prompt: str = Query(..., description="Instruction for the agent"),
    session_id: str = Query("default")
):
    """Run LangChain Agent or LangGraph workflow."""
    try:
        logger.info(f"⚡ Agent triggered: {workflow_name} session={session_id}")

        # 1) LangChain agent calling
        if workflow_name.lower() == "tool-agent":
            agent = build_agent()
            result = agent.invoke({"input": prompt})
            return AgentResponse(agent="tool-agent", query=prompt, result=result)

        # 2) LangGraph workflows
        from app.services.agent_services import run_langgraph_agent
        result = run_langgraph_agent(workflow_name, prompt)

        return AgentResponse(agent=workflow_name, query=prompt, result=result)

    except Exception as e:
        logger.exception("❌ Agent Execution Error")
        raise HTTPException(status_code=500, detail=str(e))
