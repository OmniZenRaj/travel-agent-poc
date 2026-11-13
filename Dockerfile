FROM python:3.12-slim
# uv, copied from its official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

WORKDIR /app

# Dependencies first: this layer is reused until pyproject.toml or uv.lock changes
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Code last: changes here don't reinstall dependencies
COPY *.py ./

CMD ["uv", "run", "--no-sync", "python", "trip_workflow.py"]