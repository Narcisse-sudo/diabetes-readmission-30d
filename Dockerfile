# Application web (API et site)
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.17 /uv /bin/

WORKDIR /projet

# Paquets de l'application, aux versions de uv.lock
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-default-groups --group app

# Application, modèle retenu et résultats affichés sur le site
COPY app ./app
COPY results/tables ./results/tables
COPY results/figures ./results/figures
COPY results/models/modele_final ./results/models/modele_final

RUN useradd --no-create-home application
USER application

EXPOSE 8000
# L'hébergeur donne son port dans PORT. Sans lui, l'application est sur le port 8000
CMD ["sh", "-c", "exec .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
