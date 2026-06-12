from pydantic import BaseModel


class PredictionRequest(BaseModel):

    Quantity: int

    UnitPrice: float

    purchase_hour: int

    CountryIndex: int