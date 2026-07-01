FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir --default-timeout=120 -r requirements.txt

COPY . .

EXPOSE 8501
EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port 8000 & python -m streamlit run app/streamlit_app.py --server.port=8501 --server.address=0.0.0.0"]