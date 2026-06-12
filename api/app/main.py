from fastapi import FastAPI

from app.routers.prediction import router

app = FastAPI()

app.include_router(router)