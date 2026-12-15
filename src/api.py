# REST API: tek baglanti icin hibrit tahmin ve model istatistikleri
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.hybrid import predict_hybrid
from src.models import METRICS_PATH, predict_ml

app = FastAPI(title="Hibrit Network IDS")


# gelen istegin bicimi, negatif deger kabul etmiyoruz
class Connection(BaseModel):
    dur: float = Field(ge=0)
    sbytes: int = Field(ge=0)
    dbytes: int = Field(ge=0)
    spkts: int = Field(ge=0)
    dpkts: int = Field(ge=0)
    sttl: int = Field(ge=0, le=255)


@app.post("/api/predict")
def predict(conn: Connection):
    record = conn.model_dump()
    try:
        ml_karar, ml_olasilik = predict_ml(record)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model henuz egitilmedi")
    except ValueError as hata:
        raise HTTPException(status_code=400, detail=str(hata))
    return predict_hybrid(record, ml_karar, ml_olasilik)


@app.get("/api/model-stats")
def model_stats():
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Model metrikleri henuz olusturulmadi")
    with open(METRICS_PATH, encoding="utf-8") as f:
        metrics = json.load(f)
    # dosya cok uzun, sadece ozet kismini donduruyoruz
    return {
        "best_model": metrics["best_model"],
        "features": metrics["features"],
        "test_size": metrics["test_size"],
        "test_metrics": metrics["test_metrics"],
    }