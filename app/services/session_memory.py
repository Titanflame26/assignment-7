import json
from pathlib import Path

MEMORY_PATH = Path("app_data/memory.json")
MEMORY_PATH.parent.mkdir(exist_ok=True)

def load_memory(session_id: str):
    if not MEMORY_PATH.exists():
        return []

    data = json.loads(MEMORY_PATH.read_text())
    return data.get(session_id, [])

def save_memory(session_id: str, history: list):
    if MEMORY_PATH.exists():
        data = json.loads(MEMORY_PATH.read_text())
    else:
        data = {}

    data[session_id] = history
    MEMORY_PATH.write_text(json.dumps(data, indent=2))
