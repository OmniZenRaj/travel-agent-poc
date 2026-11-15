"""A small agent that exercises the tools in travel_tools.py. It is a test harness, not the product.

Run it to see which tool the model picks, the arguments it sends and what the tool returns:
    uv run python agent.py

`create_agent` builds a LangGraph graph with two nodes: "model" (decide: answer or call tools)
and "tools" (run the calls). It loops between them until the model answers without a tool call.
"""

import datetime as dt
import uuid

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.messages import AIMessage, HumanMessage, ToolMessage

from domain_models import CallerContext
from llm import get_model
from seed import WORKERS, worker_in
from travel_tools import TOOLS

load_dotenv()

SYSTEM_PROMPT = (
    "You are a corporate travel assistant. Use the tools to look things up; never guess facts about "
    "the traveler, policy or prices. If no tool can answer, say so. Keep answers short. "
    "Today is {today} for the traveler; a date with no year means the next time that date comes."
)


@dynamic_prompt
def system_prompt(request: ModelRequest) -> str:
    """Built for every model call, not once at import: "today" is the signed-in traveler's date
    (the same one the tools count from), and it stays right in a process that runs past midnight."""
    ctx = request.runtime.context
    today = worker_in(ctx.tenant_id, ctx.traveler_id).local_date(dt.datetime.now(dt.UTC))
    return SYSTEM_PROMPT.format(today=today.isoformat())


# context_schema: the type of the per-run context. Tools read it through ToolRuntime; the model never sees it.
agent = create_agent(get_model(), TOOLS, middleware=[system_prompt], context_schema=CallerContext)


def run(traveler_id: str, text: str) -> None:
    worker = WORKERS[traveler_id]
    print(f"\n=== {worker.name} ({worker.job_title}): {text}")
    context = CallerContext(tenant_id=worker.tenant_id, traveler_id=traveler_id, trip_id=f"trip_{uuid.uuid4().hex[:8]}")
    config = {"metadata": {"tenant_id": worker.tenant_id}}  # lands on the LangSmith trace
    state_in = {"messages": [HumanMessage(text)]}
    for update in agent.stream(state_in, config, context=context, stream_mode="updates"):
        for node, change in update.items():
            for message in (change or {}).get("messages", []):
                if isinstance(message, AIMessage):
                    for call in message.tool_calls:
                        print(f"[{node}] calls {call['name']}({call['args']})")
                    if message.text:
                        print(f"[{node}] says: {message.text}")
                elif isinstance(message, ToolMessage):
                    print(f"[{node}] {message.name} -> {str(message.content)[:300]}")


if __name__ == "__main__":
    print(agent.get_graph().draw_mermaid())
    run("W-1001", "Which airport do I usually fly from, and which travel policy am I on?")
    run("W-2001", "What is my home airport?")
    run("W-1001", "Can I fly business class to Toronto? And how far ahead do I have to book?")  # travel_get_policy
    run("W-1001", "What is the weather in Toronto today?")  # no tool fits: the agent should say so
    # Real Duffel search in test mode, ruled on with the traveler's policy.
    run("W-1001", "Find me a flight from Vancouver to Toronto on December 8, coming back December 11.")
    run("W-1001", "I need to get to Toronto next month.")  # incomplete: the tool returns needs_input
