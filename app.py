from typing import Literal, Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
from src.agent import run_agent
from src.memory import Memory
from src.predict import predict_one, RISK_THRESHOLD
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot")
MODEL_VERSION = "v2"
SESSIONS = {}


class OrderIn(BaseModel):
    customer_id: str = Field(min_length=1)
    order_id: str = "NEW"
    order_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    order_hour: int = Field(ge=0, le=23)
    city: str
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1, le=20)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0, le=50)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=1, le=5)
    customer_age: float = Field(ge=18, le=100)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)


class TicketIn(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be empty")
        return v


class AskIn(BaseModel):
    message: str
    session_id: str = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk")
def predict_risk(o: OrderIn):
    p = predict_one(o.model_dump(), version=MODEL_VERSION)
    return {"risk_probability": p, "threshold": RISK_THRESHOLD, "is_high_risk": bool(p >= RISK_THRESHOLD)}


@app.post("/triage")
def triage(t: TicketIn):
    cat, conf = classify_ticket(t.text)
    return {"category": cat, "confidence": conf}


@app.post("/ask")
def ask(a: AskIn):
    mem = SESSIONS.setdefault(a.session_id, Memory())
    out = run_agent(a.message, mem)
    return {"session_id": a.session_id, "answer": out["answer"], "trace": out["trace"], "tools_called": out["tools_called"]}