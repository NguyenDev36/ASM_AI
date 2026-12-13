from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class OrderCreate(BaseModel):
    order_id: str = Field(..., min_length=1)
    customer_name: str = Field(..., min_length=1)
    total: float = Field(..., gt=0)
    product: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=1)
    product_description: str | None = None
    priority: str | None = None  # Nếu để trống, AI (Module 2) sẽ tự phân loại
    status: str = "Đang xử lý"


class OrderUpdate(BaseModel):
    customer_name: str = Field(..., min_length=1)
    total: float = Field(..., gt=0)
    product: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=1)
    product_description: str | None = None
    priority: str = "Medium"
    status: str = "Đang xử lý"


class OrderResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    order_id: str
    customer_name: str
    total: float
    product: str
    order_date: str
    product_description: str | None = None
    priority: str
    status: str


class PredictRequest(BaseModel):
    product: str = Field(..., min_length=1)
    product_description: str = Field(..., min_length=1)
    total: float | None = 0


class OrderLogResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    order_id: str
    customer_name: str
    priority: str
    email_subject: str
    email_content: str
    ai_source: str
    created_at: datetime
