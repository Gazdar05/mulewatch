# MuleWatch local scoring service (Day 22). Serves saved scores for Sep 3-8 on 127.0.0.1 inside the container.
# No data, model or score file is ever copied in: mount a folder holding docs/, models/ and data/ read-only at
# /mulewatch-root. CI mounts a toy folder (scripts/make_toy_root.py). No PyTorch: the service never loads it.
# Models evaluated on a public synthetic benchmark; not production-ready.

# python:3.12.16-slim-trixie (Debian 13), pinned by digest so a rebuild cannot pull a different image
FROM python:3.12.16-slim-trixie@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

# LightGBM needs the OpenMP runtime, which the slim image leaves out
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONPATH=/app/src
WORKDIR /app

# exact versions tested in the project's .venv, every file checked against PyPI's sha256
COPY docker/requirements.txt docker/requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps -r docker/requirements.txt && pip check

COPY src/ src/
COPY scripts/serve.py scripts/make_toy_root.py scripts/container_smoke.py scripts/

# never run as root
RUN useradd --create-home --uid 10001 mulewatch
USER mulewatch

HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 \
  CMD ["python", "-c", "import httpx; httpx.get('http://127.0.0.1:8000/health', timeout=4).raise_for_status()"]

# no EXPOSE: the service listens on 127.0.0.1 only and cannot be reached through a published port
CMD ["python", "scripts/serve.py", "--port", "8000", "--root", "/mulewatch-root"]
