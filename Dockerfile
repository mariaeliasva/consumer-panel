FROM python:3.13-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin/:$PATH"

WORKDIR /code
COPY pyproject.toml uv.lock /code/
RUN uv sync --frozen --no-install-project

COPY panel_mini.py panel_graph.py api.py /code/
COPY outputs /code/outputs

# The API key is NOT copied into the image: pass it at run time with --env-file .env
CMD ["uv", "run", "--no-sync", "fastapi", "run", "api.py", "--port", "80"]