# NLP Transformer Project

## Features
- Transformer model (DistilBERT)
- Training + inference
- FastAPI deployment
- Docker support

## Run

pip install -r requirements.txt
python src/train.py
uvicorn api.app:app --reload

## Docker

docker build -t nlp-transformer .
docker run -p 8000:8000 nlp-transformer
