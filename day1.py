from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

def get_model():
    """The only place the model is chosen. Swap providers here."""
    return init_chat_model("anthropic:claude-sonnet-5-5")


model = get_model()


# ---------------------------------------------------------------- Step 3: tools
from decimal import Decimal

from langchain.messages import HumanMessage
from langchain.tools import tool

from vendors import DuffelVendor, FlightVendor

print("\n--- Step 3: tools ---")
vendor: FlightVendor = DuffelVendor()


@tool
def search_flights(origin: str, destination: str, date: str, max_price: float | None = None) -> list[dict]:
    """Search economy flights for one adult. Use IATA airport codes (e.g. YVR).
    date is YYYY-MM-DD. max_price is an optional cap in USD; prices are USD."""
    cap = Decimal(str(max_price)) if max_price is not None else None
    return [o.model_dump(mode="json") for o in vendor.search(origin, destination, date, max_price=cap)]


model_with_tools = model.bind_tools([search_flights])
messages = [HumanMessage("Find flights Vancouver to Toronto on 2026-11-17 under $300 USD.")]

ai = model_with_tools.invoke(messages)  # 1. model REQUESTS a tool
print("stop_reason:", ai.response_metadata.get("stop_reason"))
print("tool_calls:", ai.tool_calls)
messages.append(ai)

for call in ai.tool_calls:  # 2. YOU run it
    result = search_flights.invoke(call)  # whole call in -> ToolMessage out
    print("ToolMessage:", result.content[:300], "...")
    messages.append(result)

final = model_with_tools.invoke(messages)  # 3. model answers using the data
print("AI:", final.text)
