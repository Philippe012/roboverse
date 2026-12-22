ARG CUDA_VERSION=13.3.1

FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu24.04
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv curl \
 && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /app
COPY serving/requirements.txt serving/
RUN pip install --no-cache-dir --retries 20 --timeout 120 -r serving/requirements.txt
COPY serving serving
COPY agent agent
