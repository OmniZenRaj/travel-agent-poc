"""The committed OpenAPI schema is the one contract the web UI's types are generated from."""

import json
import subprocess
import sys
from pathlib import Path

from api import create_app

SNAPSHOT = Path(__file__).resolve().parent.parent / "web" / "openapi.json"


def printed_schema() -> str:
    return json.dumps(create_app().openapi(), indent=2, sort_keys=True) + "\n"


def test_the_committed_openapi_schema_is_current():
    assert SNAPSHOT.read_text() == printed_schema(), (
        "web/openapi.json is out of date: run `uv run python api.py --openapi > web/openapi.json`. "
        "A FastAPI or Pydantic upgrade also changes it, on purpose."
    )


def test_the_openapi_flag_prints_the_schema():
    out = subprocess.run([sys.executable, "api.py", "--openapi"], cwd=SNAPSHOT.parent.parent, capture_output=True, text=True, check=True).stdout
    assert out == printed_schema()


def test_every_route_declares_its_refusals():
    paths = create_app().openapi()["paths"]
    assert {"409", "422"} <= set(paths["/trips/{trip_id}/answers"]["post"]["responses"])
    assert "401" in paths["/me"]["get"]["responses"]
    assert {"403", "409", "422", "404"} <= set(paths["/trips/{trip_id}/messages"]["post"]["responses"])
    assert "401" not in paths["/healthz"]["get"]["responses"]
