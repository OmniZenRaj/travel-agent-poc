from dotenv import load_dotenv

from llm import get_model  # the only place the model is chosen

load_dotenv()

model = get_model()


# ---------------------------------------------------------------- Step 3: tools
from decimal import Decimal

from langchain.messages import HumanMessage
from langchain.tools import tool

from domain_models import CabinClass
from vendors import DuffelVendor, FlightVendor

print("\n--- Step 3: tools ---")
vendor: FlightVendor = DuffelVendor()


@tool
def search_flights(
    origin: str,
    destination: str,
    date: str,
    return_date: str | None = None,
    max_price: float | None = None,
    max_stops: int | None = None,
) -> list[dict]:
    """Search economy flights for one adult. Use IATA airport codes (e.g. YVR).
    date and return_date are YYYY-MM-DD; omit return_date only for an explicit one-way.
    max_price is an optional cap in USD on the whole trip; prices are USD.
    max_stops is a hard filter: set 0 only when the traveler REQUIRES nonstop.
    If they merely prefer nonstop, leave it unset and rank nonstops first."""
    cap = Decimal(str(max_price)) if max_price is not None else None
    offers = vendor.search(
        origin, destination, date, return_date=return_date, max_price=cap, max_stops=max_stops
    ).offers
    return [o.model_dump(mode="json") for o in offers]


model_with_tools = model.bind_tools([search_flights])
messages = [HumanMessage("Find flights Vancouver to Toronto on 2026-11-17, returning 2026-11-20, under $400 USD.")]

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


# ------------------------------------------------- Step 4: structured output
import datetime as dt
from typing import Literal

from pydantic import BaseModel, Field

print("\n--- Step 4: structured output ---")


class TripRequest(BaseModel):
    """Structured constraints extracted from a traveler's request."""

    origin: str = Field(description="IATA airport code, e.g. YVR")
    destination: str = Field(description="IATA airport code, e.g. YYZ")
    date: dt.date = Field(description="Departure date")
    return_date: dt.date | None = Field(default=None, description="Return date; null only for a one-way")
    max_price: Decimal | None = Field(default=None, description="Price cap, only if the traveler stated one")
    currency: str = Field(default="USD", description="ISO 4217 currency of max_price")
    nonstop: Literal["require", "prefer", "any"] = Field(
        default="any", description="require = hard filter, prefer = ranking only"
    )
    cabin: CabinClass = Field(
        default="economy", description="Cabin the traveler asked for; economy unless they named another"
    )


# json_schema = Anthropic native structured output; the default (forced tool call) warns on sonnet-5-5.
extractor = model.with_structured_output(TripRequest, method="json_schema")

for text in (
    "Find flights Vancouver to Toronto on 2026-11-17, returning 2026-11-20, under $400 USD.",
    "I need to get from Prince George to Halifax Nov 20, back Nov 24, nonstop only.",
    "Vancouver to Toronto next Tuesday, home Friday, ideally direct, budget 600 CAD.",
    "Book me business class Vancouver to Toronto on Nov 17, returning Nov 19.",
):
    trip = extractor.invoke(f"Today is {dt.date.today()}. {text}")  # returns a TripRequest, not a message
    print(type(trip).__name__, trip.model_dump(mode="json"))

    # Thin AI layer: the model extracted constraints; code decides how to apply them.
    # SHORTCUT: cabin is the traveler's ASK, searched as-is. Real fix: policy code (traveler level,
    # flight duration) decides the allowed cabin; an over-policy ask is downgraded or sent for exception approval.
    # "require" is a hard filter (max_stops=0); "prefer" is ranking only, applied after the search.
    offers = vendor.search(
        trip.origin,
        trip.destination,
        trip.date.isoformat(),
        return_date=trip.return_date.isoformat() if trip.return_date else None,
        max_price=trip.max_price,
        max_stops=0 if trip.nonstop == "require" else None,
        currency=trip.currency,
        cabin=trip.cabin,
    ).offers
    if trip.nonstop == "prefer":
        offers = sorted(offers, key=lambda o: (o.max_stops > 0, o.price))
    for o in offers:
        print("  ", o.describe())
    if not offers:
        print("   no offers")
