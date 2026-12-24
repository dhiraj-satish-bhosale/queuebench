FROM python:3.11-slim
WORKDIR /bench
COPY *.py results.json ./
CMD ["python", "-m", "unittest", "-v"]
