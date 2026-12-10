FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Ejecuta ETL, graficos y entrenamiento al construir la imagen
RUN python main.py

EXPOSE 5000
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "src.app:app"]
