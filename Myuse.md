# Terminal 1 — API
call .venv\Scripts\activate.bat
uvicorn api.main:app --reload --port 8000

# Terminal 2 — UI
call .venv\Scripts\activate.bat
streamlit run ui/app.py

C003 ORD0017

Compacting your chat history, this may take a moment.

Conversation Summary
Project Goal : Build a full e-commerce AI support agent from scratch matching a resume bullet point — LangGraph + Azure OpenAI + FastMCP + multi-agent architecture + RAG + observability

Phase 1 — Data Layer : Created SQLite DB with 3 tables (customers, products, orders), 10 customers, 15 products, 35 orders (30 random + 5 pinned), and 6 policy markdown files. All tests passed.

Phase 2 — Vector Store : Embedded policy docs into ChromaDB using langchain-chroma. FakeEmbeddings fallback for dev mode. 34 chunks stored. All tests passed.

Phase 3 — MCP Server : Built mcp_server/server.py using mcp.server.fastmcp.FastMCP (native mcp 1.x) with 5 tools: policy_search, get_order, cancel_order, change_size, escalate_to_human. All 37 checks passed.

Phase 4 — MCP Client : Built mcp_client/client.py using mcp.client.stdio + langchain-mcp-adapters. Resolved version conflict (fastmcp 4.x vs mcp 1.x) by uninstalling fastmcp and using native mcp.server.fastmcp. All 22 checks passed.

Phase 5 — LangGraph Multi-Agent : Built supervisor + 4 async sub-agents (rag, order, action, escalation) + StateGraph. Fixed async issues (MCP tools are async-only, graph must use ainvoke). Built _SmartFakeChatModel for dev mode intent detection. All 20 checks passed.

Phase 6 — Observability : Built MetricsCollector (p95 latency, success rate, escalation rate, RAG groundedness), LangSmith tracer config, and _InstrumentedTool subclass wrapper. All 40 checks passed.

Phase 7 — FastAPI + Streamlit : Built FastAPI with /chat, /order/{id}, /metrics, /health endpoints + Streamlit UI with sidebar metrics, quick-action buttons, intent badges. Used LifespanManager + httpx.AsyncClient for testing. All 37 checks passed.

Files and Code Summary
data/seed_db.py: Seeds SQLite with 10 customers, 15 products, 35 orders. Pinned orders: ORD9001 (C001, processing), ORD9002 (C002, shipped+tracking), ORD9003 (C003, delivered), ORD9004 (C004, processing), ORD9005 (C005, cancelled). ASCII-only output for Windows cp1252.

data/policies/*.md: 6 markdown files: returns, shipping, sizing, cancellation, payment, exchanges.

db/ecommerce.db: SQLite with tables: customers, products, orders.

vectorstore/ingest.py: load_and_chunk_policies() → MarkdownHeaderTextSplitter + RecursiveCharacterTextSplitter(500,50) → 34 chunks. build_embeddings() returns FakeEmbeddings(1536) if placeholder key, else AzureOpenAIEmbeddings. load_vectorstore() for runtime use.

mcp_server/server.py: Uses from mcp.server.fastmcp import FastMCP. 5 tools with docstring-based arg descriptions. Guards: cancel/change_size only if status= processing. _tickets dict for escalation. datetime.utcnow() deprecation warning (harmless).

mcp_client/client.py: get_mcp_tools() async context manager using StdioServerParameters + stdio_client + ClientSession + load_mcp_tools(). SERVER_SCRIPT points to mcp_server/server.py, uses sys.executable.

agents/state.py: AgentState TypedDict with messages (add_messages), customer_id, order_id, intent, escalated, resolved.

agents/llm.py: _SmartFakeChatModel(BaseChatModel) inspects only last HumanMessage content for intent keywords to avoid matching system prompt. Returns AzureChatOpenAI when real key present.

agents/supervisor.py: supervisor_node() calls LLM with JSON-only system prompt, parses intent/customer_id/order_id. Returns only routing fields (no messages append). route_intent() maps intent → node name.

agents/rag_agent.py: async def rag_agent_node() — await tools["policy_search"].ainvoke(), parses chunks, calls LLM to synthesise answer.

agents/order_agent.py: async def order_agent_node() — checks for order_id, calls get_order, formats structured reply.

agents/action_agent.py: async def action_agent_node() — handles cancel/change_size, extracts missing fields via LLM, validates, calls appropriate tool.

agents/escalation_agent.py: async def escalation_agent_node() — builds conversation summary, calls escalate_to_human, returns ticket ID.

graph/workflow.py: build_graph(tools) uses functools.partial to bind tool_map into async nodes. StateGraph with conditional edges from supervisor. All sub-agents → END. get_initial_state() helper.

observability/metrics.py: MetricsCollector with time_tool() context manager, record_run(), record_rag_scores(), tool_success_rate(), tool_p95_latency_ms(), escalation_rate(), avg_rag_groundedness() (normalised L2 score), report(), print_report(). Singleton metrics exported.

observability/tracer.py: is_tracing_enabled(), get_run_config() returns RunnableConfig with tags + metadata for LangSmith, trace_summary().

observability/instrumented_workflow.py: _InstrumentedTool(BaseTool) subclass (not monkey-patch — Pydantic v2 blocks setattr). Wraps ainvoke to record latency/success and extract RAG scores. instrument_tools() + run_with_observability() adds _run_ms and _session_id to result.

api/main.py: FastAPI with lifespan context manager (builds graph once at startup, keeps MCP subprocess alive). Endpoints: GET /health, POST /chat → run_with_observability(), GET /order/{order_id} → direct SQLite, GET /metrics → metrics.report(). CORS enabled.

ui/app.py: Streamlit UI. Sidebar: customer_id/order_id inputs, quick-action buttons, live metrics panel. Main: chat history, intent badge with colour coding, chat input disabled after escalation, session_id + run_ms caption per reply.

tests/test_phase1-7.py: All test files use ASCII-only output. Phase 7 uses LifespanManager + httpx.AsyncClient(ASGITransport) for in-process API testing.

Key Insights
CRITICAL — Package versions : mcp==1.29.1 + langchain-mcp-adapters==0.3.2 + native mcp.server.fastmcp.FastMCP. The standalone fastmcp package (any version) conflicts and must NOT be installed.

CRITICAL — Async : MCP tools from langchain-mcp-adapters are async-only ( StructuredTool with no sync _run). All agent nodes must be async def and graph must use graph.ainvoke().

CRITICAL — Pydantic v2 : Cannot monkey-patch BaseTool.ainvoke — must subclass instead ( _InstrumentedTool).

Dev mode : All components auto-detect placeholder credentials and fall back to fake implementations (FakeEmbeddings, _SmartFakeChatModel) — no real API keys needed for testing.

Windows : All print statements use ASCII-only (no emoji) due to cp1252 encoding.

Supervisor : Must return only routing fields (not append to messages) to avoid leaking JSON into agent replies.

SmartFakeChatModel : Must inspect only the last HumanMessage, not combined system+user text, to avoid matching intent keywords in the system prompt itself.

Project root : c:\Users\mjkat\Documents\TO DO PROJECTS\E Commerce\ecommerce-agent

Venv : .venv inside project root, activated with call .venv\Scripts\activate.bat

Domain : Fashion/apparel e-commerce (size changes, clothing products)

Most Recent Topic
Topic : Phase 7 — FastAPI backend + Streamlit UI

Progress : Fully complete. All 37 checks passed.

Tools Used :

executeBash (pip install fastapi streamlit) : Both installed successfully. uvicorn already present.

executeBash (mkdir api ui) : Created directories.

fsWrite api/main.py : FastAPI app with lifespan (MCP graph built once at startup), 4 endpoints, Pydantic schemas, CORS middleware.

fsWrite ui/app.py : Streamlit chat UI with sidebar (customer/order inputs, quick actions, metrics), intent badges, escalation banner, session tracking.

fsWrite tests/test_phase7.py : Test using LifespanManager + httpx.AsyncClient(ASGITransport) — triggers FastAPI lifespan so graph is ready before tests run.

executeBash (pip install asgi-lifespan) : Installed to trigger FastAPI lifespan in tests.

executeBash (python tests/test_phase7.py) : All 37 checks passed. Live metrics showed escalation_rate=0.25, RAG groundedness=0.4125, tools tracked: policy_search, get_order, cancel_order, escalate_to_human.

executeBash (pip freeze > requirements.txt) : Generated full requirements.txt.