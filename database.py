import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.pool import NullPool

# Nạp biến môi trường từ file .env (khi chạy local)
load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:nguyen2k7@localhost:5432/fastapi_db",
)

# Chuẩn hóa prefix nếu Supabase trả về postgres:// thay vì postgresql://
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

# Khi deploy lên Vercel (môi trường serverless) hoặc dùng Supavisor cổng 6543,
# dùng NullPool để tránh lỗi tràn kết nối database
is_serverless = bool(os.getenv("VERCEL")) or ":6543" in DATABASE_URL
engine_kwargs = {"pool_pre_ping": True}
if is_serverless:
    engine_kwargs["poolclass"] = NullPool

engine = create_engine(DATABASE_URL, **engine_kwargs)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """Hàm cung cấp phiên kết nối database cho từng request API."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
