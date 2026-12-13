from datetime import datetime
from sqlalchemy import Column, String, Float, Integer, Text, DateTime
from database import Base


class Order(Base):
    """Bảng lưu thông tin đơn hàng (Module 1)."""
    __tablename__ = "orders"

    order_id = Column(String, primary_key=True, index=True)
    customer_name = Column(String, nullable=False)
    total = Column(Float, nullable=False)
    product = Column(String, nullable=False)
    order_date = Column(String, nullable=False)
    product_description = Column(Text, nullable=True)
    priority = Column(String, default="Medium", nullable=False)  # High / Medium / Low
    status = Column(String, default="Đang xử lý", nullable=False)


class OrderLog(Base):
    """Bảng lưu nhật ký email phản hồi tự động của AI cho đơn hàng High (Module 3)."""
    __tablename__ = "order_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    order_id = Column(String, index=True, nullable=False)
    customer_name = Column(String, nullable=False)
    priority = Column(String, nullable=False)
    email_subject = Column(String, nullable=False)
    email_content = Column(Text, nullable=False)
    ai_source = Column(String, default="OpenAI API", nullable=False)
    created_at = Column(DateTime, default=datetime.now, nullable=False)


class User(Base):
    """Bảng tài khoản quản trị viên để đăng nhập và khôi phục mật khẩu."""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    username = Column(String, unique=True, index=True, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    full_name = Column(String, nullable=False)
    password_hash = Column(String, nullable=False)
