"""
graph_router.py
----------------
Central registry & execution for all LangGraph workflows.

This file connects:
- summarizer workflow
- search workflow
- rag workflow
- tool-router workflow (decision between weather/news/search)
"""

from app.agents.graph_tool_router import build_tool_router_graph




# ---------------------------------------------------------
# Registry of all available workflows
# ---------------------------------------------------------
GRAPH_REGISTRY = {
    "tool-router": build_tool_router_graph,  
}


# ---------------------------------------------------------
# Execute a workflow by name
# ---------------------------------------------------------
def run_graph(workflow_name: str, input_data: dict):
    """
    Execute a LangGraph workflow dynamically by name.

    Args:
        workflow_name (str): Name of the workflow ("tool-router", "summarizer", etc)
        input_data (dict): Initial state for the graph

    Returns:
        dict: Output state returned from the workflow

    """

    workflow_name = workflow_name.lower()

    if workflow_name not in GRAPH_REGISTRY:
        return {
            "error": f"Workflow '{workflow_name}' not found.",
            "available_workflows": list(GRAPH_REGISTRY.keys())
        }

    # Build the graph
    build_fn = GRAPH_REGISTRY[workflow_name]
    graph = build_fn()

    # Execute it
    result = graph.invoke(input_data)

    return result
