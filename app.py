from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import joblib
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = "modelo_wine_keras.keras"
META_PATH = "metadados_wine.joblib"

arte: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    arte["modelo"] = tf.keras.models.load_model(MODEL_PATH)
    arte["meta"] = joblib.load(META_PATH)
    yield
    arte.clear()


app = FastAPI(title="DSI0042 Wine Classifier API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    atributos: Dict[str, Optional[float]] = Field(..., description="13 atributos químicos na escala original")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "classes": arte["meta"]["classes"]}


@app.post("/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    meta = arte["meta"]
    features = meta["features"]
    classes = meta["classes"]

    faltantes = [col for col in features if col not in req.atributos]
    if faltantes:
        raise HTTPException(
            status_code=400,
            detail={"status": "erro", "codigo": 400, "mensagem": f"Campos ausentes: {faltantes}"},
        )

    vetor = np.array(
        [[np.nan if req.atributos[col] is None else float(req.atributos[col]) for col in features]],
        dtype=np.float64,
    )

    if np.isnan(vetor).any():
        raise HTTPException(
            status_code=400,
            detail="Valores ausentes (null) não suportados neste imputer (ajustado com 14 colunas incluindo target).",
        )

    vetor_escalado = meta["scaler"].transform(vetor)
    probs = arte["modelo"].predict(vetor_escalado, verbose=0)[0]
    idx_pred = int(np.argmax(probs))

    return {
        "status": "sucesso",
        "modelo": "mlp_wine_e2e",
        "classe_id": idx_pred,
        "classe_nome": str(classes[idx_pred]),
        "confianca": round(float(probs[idx_pred]), 4),
        "probabilidades": {str(nome): round(float(p), 4) for nome, p in zip(classes, probs)},
    }
