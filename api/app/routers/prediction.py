from fastapi import APIRouter

from app.schemas.prediction_schema import PredictionRequest

from app.services.model_service import predict_output

router = APIRouter()


@router.get("/")
def home():

    return {
        "message": "ML API Running"
    }


@router.post("/predict")
def predict(data: PredictionRequest):

    prediction = predict_output(data)

    return {
        "prediction": prediction
    }