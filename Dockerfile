FROM python:3.11
WORKDIR /app
COPY . .

RUN pip install -r requirments.txt

CMD ["uvicorn","API:app","--host","0.0.0.0","--port","10000"]