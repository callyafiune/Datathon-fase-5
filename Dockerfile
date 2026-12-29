FROM python:3.11.18-slim-bookworm AS dependencias
WORKDIR /instalacao
COPY requirements.txt .
# O diretório opcional permite instalar as mesmas versões em uma construção sem rede.
COPY pacotes/ ./pacotes/
ARG PIP_NO_INDEX=0
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --disable-pip-version-check --no-cache-dir \
       --find-links=./pacotes --only-binary=:all: --require-hashes -r requirements.txt \
    && /opt/venv/bin/pip check

FROM python:3.11.18-slim-bookworm
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    HOME=/tmp \
    DO_NOT_TRACK=1 \
    MLFLOW_DISABLE_TELEMETRY=true \
    MLFLOW_TRACKING_URI=sqlite:////app/artefatos/mlflow.db \
    GIT_PYTHON_REFRESH=quiet \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1
WORKDIR /app
RUN groupadd --gid 10001 suporte \
    && useradd --uid 10001 --gid suporte --no-create-home --home-dir /tmp \
       --shell /usr/sbin/nologin suporte \
    && mkdir dados artefatos relatorios mlruns mlartifacts \
    && chown 10001:10001 dados artefatos relatorios mlruns mlartifacts
COPY --from=dependencias /opt/venv /opt/venv
COPY uv.lock .
COPY src/copiloto/*.py src/copiloto/
COPY manual/manual.pdf manual/manual.pdf
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=4 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/saude', timeout=3)"]
CMD ["sh", "-ec", "if [ ! -s artefatos/modelo.joblib ]; then python -m copiloto.treino; fi; exec uvicorn copiloto.api:app --host 0.0.0.0 --port 8000 --no-access-log"]
