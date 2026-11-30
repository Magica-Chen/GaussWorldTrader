FROM node:24-bookworm-slim AS codex
RUN npm install --global @openai/codex@0.157.0 && npm cache clean --force

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    HOME=/home/trader \
    CODEX_HOME=/home/trader/.codex \
    XDG_CACHE_HOME=/tmp/cache \
    MPLCONFIGDIR=/tmp/matplotlib
COPY --from=codex /usr/local/bin/node /usr/local/bin/node
COPY --from=codex /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s /usr/local/lib/node_modules/@openai/codex/bin/codex.js /usr/local/bin/codex \
    && groupadd --gid 1000 trader \
    && useradd --uid 1000 --gid trader --create-home trader \
    && mkdir -p /home/trader/.codex /app/results \
    && chown -R trader:trader /home/trader /app
WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
COPY examples/docker/constraints.txt /tmp/constraints.txt
RUN python -m pip install --only-binary=ta-lib -r /tmp/requirements.txt -c /tmp/constraints.txt
COPY --chown=trader:trader src ./src
COPY --chown=trader:trader main_cli.py gauss_bot.py watchlist.json ./
USER trader
EXPOSE 3721
CMD ["python", "-m", "streamlit", "run", "src/ui/dashboard.py", "--server.address=0.0.0.0", "--server.port=3721", "--server.headless=true", "--browser.gatherUsageStats=false"]
