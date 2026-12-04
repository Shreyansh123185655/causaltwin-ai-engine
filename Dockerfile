FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Verify pre-trained weights exist in build context
RUN test -f models/causaltwin.pt && chmod +x run.sh

EXPOSE 7860

ENV PORT=7860
ENV CAUSALTWIN_API_URL=http://127.0.0.1:8000

CMD ["./run.sh"]
