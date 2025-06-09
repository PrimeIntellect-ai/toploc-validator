# Use Python 3.11 slim image as base
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install uv
RUN pip install --no-cache-dir uv

# Copy the package and dependency files
COPY pyproject.toml uv.lock ./
COPY toplocvalidator/ ./toplocvalidator/
COPY README.md ./

# Install dependencies using uv sync
RUN uv sync --extra gcp

# Torch dynamo stuff happens when TP > 1
# So we need to install build-essential for gcc
RUN apt-get update && apt-get install -y --no-install-recommends --force-yes build-essential

# Copy the create_ckpt_0.py file
COPY create_ckpt_0.py ./

# Expose the port the app runs on
EXPOSE 8000

# Use VLLM V0
ENV VLLM_USE_V1=0

# Set GCP_PULL_TIMEOUT to 60s
ENV GCP_PULL_TIMEOUT=60

# Command to run the server
# Using --host 0.0.0.0 to make it accessible outside container
# Default validation time of 5 seconds, can be overridden with docker run command
ENTRYPOINT ["uv", "run", "python", "-m", "toplocvalidator.server"]
CMD ["--debug-validation-time", "5.0"] 