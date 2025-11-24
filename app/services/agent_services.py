"""
agent_services.py
------------------
Helper functions for external tool-using agents:
- Weather Agent
- News Agent
- LangGraph Workflow Agent (stub)
"""

import logging
import requests
from app.core.config import settings

logger = logging.getLogger(__name__)


# ==========================================================
# WEATHER AGENT
# ==========================================================
def weather_agent(city: str) -> dict:
    """
    Fetch real-time weather using OpenWeatherMap.
    Falls back to mock data if API key not available.
    """

    api_key = getattr(settings, "WEATHER_API_KEY", None)

    if not api_key:
        logger.warning("🌦 WEATHER_API_KEY missing → returning mock weather data")
        return {
            "city": city,
            "temperature": "28°C",
            "description": "Clear sky (mock data)",
            "humidity": "45%",
        }

    try:
        url = (
            f"http://api.openweathermap.org/data/2.5/weather"
            f"?q={city}&appid={api_key}&units=metric"
        )

        response = requests.get(url, timeout=10)
        data = response.json()

        return {
            "city": city,
            "temperature": f"{data['main']['temp']}°C",
            "description": data["weather"][0]["description"],
            "humidity": f"{data['main']['humidity']}%",
        }

    except Exception as e:
        logger.exception("❌ Weather API failed — returning mock weather")
        return {
            "city": city,
            "temperature": "27°C",
            "description": "Data unavailable (mock fallback)",
            "humidity": "50%",
        }


# ==========================================================
# NEWS AGENT
# ==========================================================
def news_agent(topic: str) -> dict:
    """
    Fetch top headlines from NewsAPI.
    Falls back to mock headlines if API key missing.
    """

    api_key = getattr(settings, "NEWS_API_KEY", None)

    if not api_key:
        logger.warning("📰 NEWS_API_KEY missing → returning mock news")
        return {
            "topic": topic,
            "headlines": [
                f"Latest breakthrough in {topic} shakes the industry (mock)",
                f"Experts discuss future of {topic} (mock)",
                f"How {topic} is evolving rapidly (mock)",
            ],
        }

    try:
        url = (
            f"https://newsapi.org/v2/everything?"
            f"q={topic}&apiKey={api_key}"
        )
        response = requests.get(url, timeout=10)
        articles = response.json().get("articles", [])

        top_headlines = [a["title"] for a in articles[:5]]

        return {
            "topic": topic,
            "headlines": top_headlines,
        }

    except Exception as e:
        logger.exception("❌ News API failed — using mock headlines")
        return {
            "topic": topic,
            "headlines": [
                f"Trending {topic} update unavailable (mock)",
                f"No live data — fallback {topic} headline (mock)"
            ],
        }


from app.agents.graph import run_graph


def run_langgraph_agent(workflow_name: str, prompt: str) -> dict:
    """
    Execute a REAL LangGraph workflow.

    The workflow_name must match an entry inside:
        app/agents/graph_router.py → GRAPH_REGISTRY

    Input passed to graph:
        - For summarizer: {"text": prompt}
        - For search:     {"query": prompt}

    Returns:
        {
            "workflow": <workflow_name>,
            "result": <graph_output>
        }
    """

    try:
        logger.info(f"🤖 Running LangGraph workflow '{workflow_name}'")

        # Input structure required by your LangGraph graphs
        input_data = {
            "text": prompt,
            "query": prompt,
        }

        result = run_graph(workflow_name, input_data)

        return {
            "workflow": workflow_name,
            "result": result
        }

    except Exception as e:
        logger.exception("❌ LangGraph workflow execution failed")
        return {
            "workflow": workflow_name,
            "error": str(e)
        }

