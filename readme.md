Production Ready RAG Assistant using langgraph+langchain+Chromadb

Features
--->External agent capabilites such as access to weather,news
--->Context memory
--->Multiple file format support

```
Project structure::

project-root/
├─ app/
│  ├─ main.py                         # FastAPI app entrypoint (startup/shutdown hooks)
│  ├─ api/
│  │  ├─ upload.py                    # POST /upload (documents)
│  │  ├─ query.py                     # POST /query (conversational QA)
│  │  ├─ documents.py                 # GET/DELETE /documents
│  │  ├─ chat.py                      # conversational endpoints (session-based)
│  │  └─ agents.py                    # endpoints to run agents (news, weather, actions)
│  ├─ services/
│  │  ├─ file_readers.py              # read pdf/txt/docx/pptx and OCR fallback
│  │  ├─ docs_service.py              # chunking, preprocessing pipeline
│  │  ├─ embedding_service.py         # OpenAI / local fallback embeddings
│  │  ├─ vector_service.py            # ChromaDB wrapper (init, add, query, delete)
│  │  ├─ rag_service.py               # retrieval + prompt-building logic
│  │  ├─ llm_service.py               # LangChain + LangGraph orchestration, LLM calls
│  │  ├─ agent_services.py            # connectors for weather/news/cache APIs
│  │  └─ session_memory.py            # conversational memory (Redis or in-memory)
│  ├─ agents/                         # LangGraph agent definitions & flows
│  │  ├─ base_agent.py
│  │  ├─ news_agent.py
│  │  └─ weather_agent.py
│  ├─ core/
│  │  ├─ config.py                    # env, constants ( CHROMA settings)
│  │  ├─ logging_config.py
│  │  └─ startup.py                   # startup hooks (connect DB, chroma)
│  ├─ db/
│  │  └─ chroma_client.py             # Chroma client initialization utilities
│  ├─ models/
│  │  └─ schemas.py                   # Pydantic models for API request/response
│  └─ utils/
│     ├─ exceptions.py
│     ├─ prompt_utils.py              # prompt templates & prompt stitching
│     └─ metrics.py                   # basic instrumentation helpers
├─ frontend/
│  ├─ streamlit_app.py                # Streamlit dashboard (upload, chat UI, docs)
├─ docker/
│  ├─ Dockerfile.backend
│  ├─ Dockerfile.frontend
│  └─ docker-compose.yml
│  
├─ requirements.txt
├─ README.md

'''

Setup:

1) Initialize virtual environment

 --> python -m venv env
  
  ->./env/Scripts/activate(windows)
  ->source env/Scripts/activate(linux)

2)Install requirements

 -->pip install -r requirements.txt

3)Run backend server

  --->Uvicorn run app.man:app

4)Run the frontend file

   --->streamlit run streamlit_app.py


   
 
