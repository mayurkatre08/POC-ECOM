"""Customer-secure e-commerce agent demo using LangChain, LangGraph, MCP, FastAPI.

This sample mirrors the architecture used in this project:
- JWT login identifies the customer
- LangGraph supervisor routes the conversation
- MCP tools expose backend operations
- backend authorization ensures each customer can only access their own data
- session memory keeps the selected order across follow-up prompts

It is a condensed version of the real app, designed for demo/interview use.
"""

import base64
import hashlib
import hmac
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

# LangChain / LangGraph imports
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, StateGraph

# MCP / tool import pattern similar to this project
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools


app = FastAPI(title="Customer Secure Ecommerce Agent")
security = HTTPBearer(auto_error=False)

JWT_SECRET = "demo-secret-change-me"

# ---------------------------------------------------------------------------
# Demo customer database
# ---------------------------------------------------------------------------
CUSTOMERS = {
    "C001": {"email": "alice@example.com", "name": "Alice"},
    "C002": {"email": "bob@example.com", "name": "Bob"},
}

ORDERS = {
    "ORD9001": {
        "order_id": "ORD9001",
        "customer_id": "C001",
        "product": "Classic White Tee",
        "status": "processing",
        "total": 19.99,
        "size": "M",
    },
    "ORD9002": {
        "order_id": "ORD9002",
        "customer_id": "C002",
        "product": "Running Sneakers",
        "status": "shipped",
        "total": 89.99,
        "size": "41",
    },
    "ORD9003": {
        "order_id": "ORD9003",
        "customer_id": "C001",
        "product": "Denim Jacket",
        "status": "delivered",
        "total": 79.99,
        "size": "L",
    },
}

SESSION_STORE: Dict[str, Dict[str, Any]] = {}

# ---------------------------------------------------------------------------
# JWT helpers
# ---------------------------------------------------------------------------
def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64decode(value: str, *, raw: bool = False) -> bytes:
    pad = value + "=" * (-len(value) % 4)
    decoded = base64.urlsafe_b64decode(pad)
    return decoded if raw else decoded.decode("utf-8")


def create_token(customer_id: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": customer_id,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=60)).timestamp()),
    }
    header = {"alg": "HS256", "typ": "JWT"}
    header_part = _b64encode(json.dumps(header, separators=(",", ":")).encode())
    payload_part = _b64encode(json.dumps(payload, separators=(",", ":")).encode())
    signing_input = f"{header_part}.{payload_part}".encode("ascii")
    signature = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_part}.{payload_part}.{_b64encode(signature)}"


def decode_token(token: str) -> str:
    try:
        header_part, payload_part, signature = token.split(".")
        signing_input = f"{header_part}.{payload_part}".encode("ascii")
        expected = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
        if not hmac.compare_digest(expected, _b64decode(signature, raw=True)):
            raise ValueError("Invalid signature")

        payload = json.loads(_b64decode(payload_part))
        if int(payload.get("exp", 0)) <= int(datetime.now(timezone.utc).timestamp()):
            raise ValueError("Token expired")

        customer_id = payload.get("sub")
        if not customer_id:
            raise ValueError("Missing subject")
        return str(customer_id)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token") from exc


def get_current_customer(credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)) -> str:
    if not credentials or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Bearer token required")
    return decode_token(credentials.credentials)


# ---------------------------------------------------------------------------
# Shared secure access helpers
# ---------------------------------------------------------------------------
def list_customer_orders(customer_id: str) -> List[dict]:
    return [order for order in ORDERS.values() if order["customer_id"] == customer_id]


def get_customer_order(customer_id: str, order_id: str) -> Optional[dict]:
    order = ORDERS.get(order_id)
    if not order:
        return None
    if order["customer_id"] != customer_id:
        return None
    return order


def get_session(session_id: str, customer_id: str) -> Dict[str, Any]:
    session = SESSION_STORE.setdefault(
        session_id,
        {
            "customer_id": customer_id,
            "selected_order_id": None,
            "messages": [],
        },
    )
    if session["customer_id"] != customer_id:
        raise HTTPException(status_code=403, detail="Session belongs to another customer")
    return session


# ---------------------------------------------------------------------------
# FastAPI auth + chat endpoints
# ---------------------------------------------------------------------------
class LoginRequest(BaseModel):
    customer_id: str
    email: str


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    order_id: Optional[str] = None


class ChatResponse(BaseModel):
    reply: str
    session_id: str


@app.post("/auth/token")
def login(req: LoginRequest):
    customer = CUSTOMERS.get(req.customer_id)
    if not customer or customer["email"].lower() != req.email.lower():
        raise HTTPException(status_code=401, detail="Invalid customer credentials")
    return {
        "access_token": create_token(req.customer_id),
        "customer_id": req.customer_id,
        "token_type": "bearer",
    }


@app.get("/orders")
def list_orders_api(customer_id: str = Depends(get_current_customer)):
    return {"orders": list_customer_orders(customer_id)}


@app.get("/orders/{order_id}")
def get_order_api(order_id: str, customer_id: str = Depends(get_current_customer)):
    order = get_customer_order(customer_id, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found for this customer")
    return {"order": order}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, customer_id: str = Depends(get_current_customer)):
    session_id = req.session_id or "demo-session"
    session = get_session(session_id, customer_id)
    session["messages"].append({"role": "user", "content": req.message})
    msg = req.message.lower().strip()

    if any(k in msg for k in ["order", "orders", "return", "cancel"]):
        orders = list_customer_orders(customer_id)
        if not orders:
            reply = "I could not find any orders for your account."
        else:
            if req.order_id:
                order = get_customer_order(customer_id, req.order_id)
                if not order:
                    reply = f"Order {req.order_id} does not belong to your account."
                elif "return" in msg:
                    order["status"] = "return_requested"
                    reply = (
                        f"Return request created for {order['order_id']} - {order['product']}. "
                        "A refund will be processed after we receive the item."
                    )
                    session["selected_order_id"] = order["order_id"]
                elif "cancel" in msg:
                    if order["status"] == "processing":
                        order["status"] = "cancelled"
                        reply = f"Order {order['order_id']} has been cancelled successfully."
                    else:
                        reply = (
                            f"Order {order['order_id']} is not eligible for cancellation because "
                            f"its status is {order['status']}."
                        )
                else:
                    reply = (
                        f"Order {order['order_id']} - {order['product']} | "
                        f"Status: {order['status']} | Total: ${order['total']}"
                    )
            else:
                lines = [
                    f"- {order['order_id']} | {order['product']} | {order['status']} | ${order['total']}"
                    for order in orders
                ]
                reply = "Here are your orders:\n" + "\n".join(lines) + "\nChoose one to continue."
    else:
        reply = "I can help with orders, returns, refunds, and support tickets."

    session["messages"].append({"role": "assistant", "content": reply})
    return ChatResponse(reply=reply, session_id=session_id)


# ---------------------------------------------------------------------------
# Secure backend tool function
# ---------------------------------------------------------------------------
def secure_order_action(customer_id: str, action: str, order_id: Optional[str] = None) -> dict:
    if not order_id:
        return {"success": False, "error": "Choose an order first."}

    order = get_customer_order(customer_id, order_id)
    if not order:
        return {"success": False, "error": "Order does not belong to this customer."}

    if action == "cancel":
        if order["status"] != "processing":
            return {"success": False, "error": f"Order is in {order['status']} and cannot be cancelled."}
        order["status"] = "cancelled"
        return {"success": True, "message": f"Order {order_id} cancelled successfully."}

    if action == "return":
        if order["status"] == "cancelled":
            return {"success": False, "error": "Cancelled orders cannot be returned."}
        order["status"] = "return_requested"
        return {"success": True, "message": f"Return request created for {order_id}."}

    return {"success": False, "error": "Unsupported action."}


# ---------------------------------------------------------------------------
# LangChain + LangGraph example
# ---------------------------------------------------------------------------
class AgentState(dict):
    """Minimal state for demo purposes."""


def get_mcp_tools() -> List[BaseTool]:
    """Load MCP tools in the same way as the main app."""
    server_script = os.path.join(os.path.dirname(__file__), "mcp_server", "server.py")
    python_exe = os.environ.get("PYTHON_EXE", os.sys.executable)

    async def _load():
        params = StdioServerParameters(command=python_exe, args=[server_script], env=None)
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await load_mcp_tools(session)

    import asyncio
    return asyncio.run(_load())


def build_langgraph_demo():
    """Create a minimal supervised workflow for the demo."""

    def supervisor_node(state: Dict[str, Any]) -> Dict[str, Any]:
        user_message = state["messages"][-1].content if state.get("messages") else ""
        msg = user_message.lower()
        if "return" in msg:
            intent = "return"
        elif "cancel" in msg:
            intent = "cancel"
        elif "order" in msg or "status" in msg:
            intent = "order_lookup"
        else:
            intent = "policy"

        state["intent"] = intent
        return state

    def order_agent_node(state: Dict[str, Any]) -> Dict[str, Any]:
        customer_id = state.get("customer_id")
        user_message = state["messages"][-1].content if state.get("messages") else ""
        orders = list_customer_orders(customer_id)
        if not orders:
            reply = "No orders found for this customer."
        else:
            reply = "\n".join(
                [f"- {o['order_id']} | {o['product']} | {o['status']} | ${o['total']}" for o in orders]
            )
        state["messages"].append(AIMessage(content=reply))
        return state

    def action_agent_node(state: Dict[str, Any]) -> Dict[str, Any]:
        customer_id = state["customer_id"]
        msg = state["messages"][-1].content.lower()
        action = "return" if "return" in msg else "cancel"
        reply = secure_order_action(customer_id, action, "ORD9001")
        state["messages"].append(AIMessage(content=json.dumps(reply)))
        return state

    def policy_agent_node(state: Dict[str, Any]) -> Dict[str, Any]:
        state["messages"].append(AIMessage(content="Return policy: items can be returned within 30 days if unused."))
        return state

    builder = StateGraph(dict)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("order_agent", order_agent_node)
    builder.add_node("action_agent", action_agent_node)
    builder.add_node("policy_agent", policy_agent_node)
    builder.set_entry_point("supervisor")

    def route(state: Dict[str, Any]) -> str:
        intent = state.get("intent", "policy")
        mapping = {
            "order_lookup": "order_agent",
            "return": "action_agent",
            "cancel": "action_agent",
            "policy": "policy_agent",
        }
        return mapping.get(intent, "policy_agent")

    builder.add_conditional_edges("supervisor", route, {
        "order_agent": "order_agent",
        "action_agent": "action_agent",
        "policy_agent": "policy_agent",
    })
    builder.add_edge("order_agent", END)
    builder.add_edge("action_agent", END)
    builder.add_edge("policy_agent", END)
    return builder.compile()


# ---------------------------------------------------------------------------
# Example usage for the demo graph
# ---------------------------------------------------------------------------
def demo_langgraph_run(customer_id: str, user_message: str):
    graph = build_langgraph_demo()
    state = {
        "customer_id": customer_id,
        "messages": [HumanMessage(content=user_message)],
    }
    return graph.invoke(state)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("sample_customer_secure_agent:app", host="127.0.0.1", port=8000, reload=False)
