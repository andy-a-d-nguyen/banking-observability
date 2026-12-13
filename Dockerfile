FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV UV_SYSTEM_PYTHON=1

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY requirements.txt .
RUN uv pip install --no-cache -r requirements.txt

COPY --chown=app:app . .

RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --create-home app
RUN chown -R app:app /app
USER app

RUN python -m src.pipeline
