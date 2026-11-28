"""FastAPI service.  uvicorn potability.api:app"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, create_model

from . import __version__, predict
from .config import PLAUSIBLE_RANGES, RAW_FEATURES

# Optional floats with physical bounds. Missing values are allowed: the pipeline imputes them.
_fields = {
    c: (float | None, Field(default=None, ge=PLAUSIBLE_RANGES[c][0], le=PLAUSIBLE_RANGES[c][1]))
    for c in RAW_FEATURES
}
WaterSample = create_model("WaterSample", **_fields)  # type: ignore[call-overload]


class Prediction(BaseModel):
    potable_probability: float
    potable: bool
    threshold: float
    guideline_flags: list[str]
    model: str
    model_version: str
    trained_on_synthetic_data: bool


app = FastAPI(
    title="Water potability API",
    version=__version__,
    description="Educational model. NOT a substitute for laboratory testing.",
)


@app.get("/health")
def health():
    try:
        _, meta = predict.load()
        return {"status": "ok", "model": meta["winner"], "trained_at": meta["trained_at"]}
    except FileNotFoundError:
        return {"status": "model_missing"}


@app.post("/predict", response_model=Prediction)
def predict_endpoint(sample: WaterSample):  # type: ignore[valid-type]
    data = sample.model_dump()
    if all(v is None for v in data.values()):
        raise HTTPException(422, "At least one measurement is required")
    try:
        return predict.predict_one(data)
    except FileNotFoundError as e:
        raise HTTPException(503, "Model not trained yet. Run `make train`.") from e
