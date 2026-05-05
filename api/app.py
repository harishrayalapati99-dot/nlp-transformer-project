from fastapi import FastAPI
from pydantic import BaseModel
import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from predict import predict

app = FastAPI()

class InputText(BaseModel):
    text: str

@app.post("/predict")
def get_prediction(data: InputText):
    return {"result": predict(data.text)}
