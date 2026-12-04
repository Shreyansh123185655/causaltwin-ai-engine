FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend ./backend
COPY frontend ./frontend
COPY models ./models
COPY data ./data
COPY run.sh .

RUN chmod +x run.sh

EXPOSE 8000 8501

CMD ["./run.sh"]
