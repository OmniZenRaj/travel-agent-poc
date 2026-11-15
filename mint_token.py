"""Print a sign-in token for a seed worker, for calling the secured local server.

    uv run python mint_token.py W-1001              # 60 minutes
    uv run python mint_token.py W-1000 --minutes 5

Use it as the Authorization header:  Bearer <token>
A development tool: it signs with AUTH_TOKEN_SECRET from .env, which a real deployment's callers
never hold. See server_auth.py.
"""

import argparse
import datetime as dt
import os
import sys

from dotenv import load_dotenv

from domain_models import CallerIdentity
from seed import WORKERS
from server_auth import MAX_LIFETIME, SECRET_VARIABLE, mint


def main() -> int:
    parser = argparse.ArgumentParser(description="Print a sign-in token for a seed worker.")
    parser.add_argument("worker_id", choices=sorted(WORKERS))
    parser.add_argument("--minutes", type=int, default=int(MAX_LIFETIME.total_seconds() // 60))
    args = parser.parse_args()
    load_dotenv(".env")
    worker = WORKERS[args.worker_id]
    lifetime = dt.timedelta(minutes=args.minutes)
    if not dt.timedelta(0) < lifetime <= MAX_LIFETIME:
        print(f"--minutes must be between 1 and {int(MAX_LIFETIME.total_seconds() // 60)}", file=sys.stderr)
        return 2
    try:
        token = mint(CallerIdentity(tenant_id=worker.tenant_id, worker_id=worker.worker_id), os.environ.get(SECRET_VARIABLE, ""), lifetime)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    print(token)
    return 0


if __name__ == "__main__":
    sys.exit(main())
