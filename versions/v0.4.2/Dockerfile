ARG PYTHON_IMAGE=python:3.11-slim-bookworm
FROM ${PYTHON_IMAGE} AS dependencies
ARG OFFLINE_WHEELS=0
COPY vendor/ /tmp/vendor/
RUN python -m venv /opt/venv \
    && if [ "$OFFLINE_WHEELS" = "1" ]; then \
         export PIP_NO_INDEX=1 PIP_FIND_LINKS=/tmp/vendor/wheels; \
       fi \
    && /opt/venv/bin/pip install --no-cache-dir setuptools==75.8.0 wheel==0.45.1 \
    && /opt/venv/bin/pip install --no-cache-dir --no-build-isolation \
         numpy==1.26.4 /tmp/vendor/contest-harness-sdk-1.0.4.tar.gz

FROM ${PYTHON_IMAGE}
WORKDIR /app
ENV PATH="/opt/venv/bin:${PATH}" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 BASELINE_CPU_THREADS=1
COPY --from=dependencies /opt/venv /opt/venv
COPY harness.py contest_submission.py adaptive_policy.py compact_policy.py conservative_policy.py ./
COPY baselines/ ./baselines/
CMD ["python3", "/app/harness.py", "describe"]
