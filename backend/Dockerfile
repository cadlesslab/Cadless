# API/backend image, multi-stage.
FROM python:3.12-slim AS build
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY pyproject.toml README.md constraints.txt ./
COPY cadless ./cadless
# Install into an isolated prefix we copy into the final stage.
# -c pins the exact resolution instead of re-resolving on every build, so an
# image built today holds the same versions as one built next month. Without it
# the build takes whatever each range permits on the day, which is how a major
# SDK release reached an image nobody had changed.
RUN pip install --no-cache-dir --prefix=/install -c constraints.txt ".[web]"

FROM python:3.12-slim AS final
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY --from=build /install /usr/local
COPY cadless ./cadless
COPY backend ./backend

# The slicer that turns an exported mesh into printable G-code. It lives in the
# image so an ordinary `make up` can print with nothing installed on the host;
# a checkout run outside this image looks for the same binary on PATH and says
# what to install when it is absent. Invoked as a separate process, so its
# AGPL terms stay its own and do not reach this project's code.
# Recommends are skipped: the CLI path used here needs the binary, not the
# desktop integration Debian suggests alongside it.
RUN apt-get update \
  && apt-get install -y --no-install-recommends prusa-slicer \
  && rm -rf /var/lib/apt/lists/*

# Pre-create /data, /staging and the worker socket's directory owned by appuser so
# a fresh named volume inherits the ownership. The uid is fixed, and the same as
# the worker image's: the two share the staging volume and the socket's, and each
# removes what the other made there.
RUN useradd -m -u 1000 appuser && mkdir -p /data /staging /run/cadless-worker \
  && chown -R appuser /app /data /staging /run/cadless-worker
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
# The graceful-shutdown timeout is backend.app's GRACEFUL_SHUTDOWN_SECS.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--timeout-graceful-shutdown", "1"]
