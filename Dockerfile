# The API only. It answers from the stored plan, so the image holds no model, data or machine learning library.
FROM python:3.14-slim

WORKDIR /app
COPY pyproject.toml requirements.lock README.md ./
COPY src ./src
RUN pip install --no-cache-dir -c requirements.lock .
COPY plan ./plan

RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["uvicorn", "demand_forecasting.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
