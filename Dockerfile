FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
WORKDIR /app
COPY cascadelab/requirements.txt /app/requirements.txt
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu \
    && python -m pip install -r requirements.txt \
    && python -m pip install --no-deps hebo==0.3.6
COPY cascadelab /app/cascadelab
COPY work/run_table8.py work/table8_metrics.py work/table8_replay.py work/table8_bo.py /app/work/
COPY work/table8_replay_summary.json work/table8_intervals.json /app/work/
COPY work/table8-robustness/seed-2027/summary.json /app/work/table8-robustness/seed-2027/
COPY work/table8-robustness/seed-2028/summary.json /app/work/table8-robustness/seed-2028/
COPY work/table8-robustness/seed-2029/summary.json /app/work/table8-robustness/seed-2029/
USER app
EXPOSE 7860
CMD ["python", "-u", "cascadelab/bootstrap.py"]
