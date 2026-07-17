FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY data ./data
RUN pip install --no-cache-dir .

ENTRYPOINT ["posttrain-lab"]
CMD ["validate", "configs/sft-demo.toml"]

