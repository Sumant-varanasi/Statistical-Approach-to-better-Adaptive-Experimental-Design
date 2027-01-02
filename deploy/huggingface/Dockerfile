# Hugging Face Space: builds the Reactor Advisor's public demo straight from the GitHub repository.
# Only this file and README.md (the Space card) go into the Space; see deploy/README.md.
# To pick up new commits from GitHub: Space > Settings > Factory rebuild.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ACOD_HOSTED=1 \
    PORT=7860

ARG REPO=https://github.com/Sumant-varanasi/Statistical-Approach-to-better-Adaptive-Experimental-Design.git
ARG BRANCH=main

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user
RUN git clone --depth 1 --branch "${BRANCH}" "${REPO}" app
WORKDIR /home/user/app
RUN pip install --no-cache-dir --user -r requirements.txt

EXPOSE 7860
CMD ["python", "reactor_ui.py", "--hosted"]
