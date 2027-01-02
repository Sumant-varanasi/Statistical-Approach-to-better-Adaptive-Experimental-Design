# The public demo of the Reactor Advisor (reactor_ui.py --hosted).
#
#   docker build -t reactor-advisor .
#   docker run --rm -p 7860:7860 reactor-advisor        # then open http://localhost:7860
#
# The Hugging Face Space (deploy/huggingface/) builds the same image from the GitHub repository.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ACOD_HOSTED=1 \
    PORT=7860

RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .
RUN chown user:user /home/user/app
USER user

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT', '7860'), timeout=4)"
CMD ["python", "reactor_ui.py", "--hosted"]
