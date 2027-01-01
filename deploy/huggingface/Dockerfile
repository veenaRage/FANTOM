# The transfer-learning server as a Docker Space of Hugging Face; deploy.py uploads it together with the package.
FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /app
COPY --chown=user pyproject.toml PACKAGE.md LICENSE ./
COPY --chown=user atfpm ./atfpm
RUN mv PACKAGE.md README.md && pip install --no-cache-dir ".[server]" && mkdir -p /data && chown user /data
USER user
ENV HOME=/home/user NUMBA_CACHE_DIR=/home/user/numba PYTHONUNBUFFERED=1
WORKDIR /home/user
EXPOSE 7860
# /home/user is emptied at every restart; the bucket that is mounted at /data stays. ATFPM_SERVER_KEY is a secret of the Space.
CMD ["python", "-m", "atfpm.agent.server", "--folder", "/home/user/pool", "--persist", "/data", "--host", "0.0.0.0", \
     "--port", "7860", "--public", "--behind-proxy"]
