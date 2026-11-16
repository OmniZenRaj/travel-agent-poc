# The UI, built once and copied into the service image below. The service serves it on its own
# origin when UI_DIST is set (api.py); locally the UI runs on the Vite dev server instead.
# The build machine's own platform: the output is static files, so it never needs emulating.
FROM --platform=$BUILDPLATFORM node:24-slim AS ui
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
# `npm run build` regenerates the API types from the committed openapi.json first (prebuild).
RUN npm run build

FROM python:3.12-slim
# uv, copied from its official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

WORKDIR /app

# Dependencies first: this layer is reused until pyproject.toml or uv.lock changes
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# The RDS certificate authorities, so a database URL can say sslmode=verify-full
# (&sslrootcert=/app/rds-ca.pem): the server's certificate is checked against them, and that it is
# for the host named. Not used locally, where the database is on this machine.
ADD --chmod=644 https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem /app/rds-ca.pem

# Code last: changes here don't reinstall dependencies. db/ holds the SQL migrations, which the
# same image applies (`python db.py bootstrap`, `python db.py migrate`) as a one-off task before
# the service is started or updated.
COPY *.py ./
COPY db ./db
COPY --from=ui /web/dist ./web-dist

# The service runs as a user that owns nothing in the image, straight from the environment built
# above (uv itself wants a cache directory at run time, which that user does not have).
RUN useradd --system --no-create-home travelagent
USER travelagent
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

EXPOSE 8080
# The trip service (api.py). It refuses to start without DATABASE_URL and AUTH_TOKEN_SECRET, or
# against a database it is connected to as more than the restricted role.
# The one-off database tasks use the same image:  python db.py bootstrap  /  python db.py migrate
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8080"]
