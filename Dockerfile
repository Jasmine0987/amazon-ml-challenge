FROM python:3.11-slim

# Environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ER_ROOT=/workspace

# Install system dependencies for LightGBM
# On Windows, you would need Visual C++ Redistributable
# On Debian/Ubuntu-based systems:
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Create working directory
WORKDIR /workspace

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source code
COPY src/ /workspace/src/
COPY utils/ /workspace/utils/
COPY references/ /workspace/references/
COPY config.yaml /workspace/config.yaml
COPY run_pipeline.py /workspace/run_pipeline.py
COPY SKILL.md /workspace/SKILL.md

# Set environment
WORKDIR /workspace

# Default command: show help
CMD ["python", "run_pipeline.py", "--help"]

# Expose no ports (this is a batch processing tool)