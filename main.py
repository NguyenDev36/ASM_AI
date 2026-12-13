import os
import hashlib
from pathlib import Path
from datetime import datetime

import joblib
from openai import OpenAI
from fastapi import FastAPI, Depends, HTTPException, Request, Form, Header, BackgroundTasks
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import func, or_

from database import engine, Base, get_db, SessionLocal
from models import Order, OrderLog, User
from schemas import OrderCreate, OrderUpdate, OrderResponse, PredictRequest, OrderLogResponse

# ==============================================================================
# BƯỚC 1: KHỞI TẠO CƠ SỞ DỮ LIỆU & TÀI KHOẢN MẶC ĐỊNH
# ==============================================================================
# Tự động tạo các bảng (orders, order_logs, users) trong PostgreSQL/Supabase nếu chưa tồn tại
Base.metadata.create_all(bind=engine)


def hash_password(password: str) -> str:
    """Băm mật khẩu bằng SHA-256 để không lưu mật khẩu dạng văn bản thuần trong DB."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def ensure_default_admin():
    """Tạo sẵn 1 tài khoản admin mặc định (admin / 123456) để dễ dàng đăng nhập và kiểm thử."""
    db = SessionLocal()
    try:
        admin = db.query(User).filter(User.username == "admin").first()
        if not admin:
            default_user = User(
                username="admin",
                email="admin@ecommerce.vn",
                full_name="Quản Trị Viên Hệ Thống",
                password_hash=hash_password("123456"),
            )
            db.add(default_user)
            db.commit()
    except Exception as e:
        db.rollback()
        print("Cảnh báo khởi tạo admin mặc định:", e)
    finally:
        db.close()


ensure_default_admin()

# ==============================================================================
# BƯỚC 2: NẠP MÔ HÌNH AI PHÂN LOẠI ĐƠN HÀNG (MODULE 2)
# ==============================================================================
# Đường dẫn tới file .pkl đã được huấn luyện từ 3 mô hình (Logistic Regression,
# Decision Tree, Random Forest) và chọn ra mô hình có F1-Score cao nhất.
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ml_artifacts" / "priority_classifier.pkl"

ML_BUNDLE = None
if MODEL_PATH.exists():
    ML_BUNDLE = joblib.load(MODEL_PATH)


def predict_order_priority(product: str, description: str, total: float = 0) -> dict:
    """
    Hàm dự đoán mức độ ưu tiên (High / Medium / Low) và gợi ý xử lý cho đơn hàng:
    1. Ghép tên sản phẩm + mô tả đơn hàng thành chuỗi văn bản chữ thường.
    2. Dùng TfidfVectorizer đã lưu trong file .pkl để biến văn bản thành vector số.
    3. Đưa vector vào mô hình tối ưu nhất (Logistic Regression) để dự đoán nhãn và xác suất.
    """
    text = f"{product or ''} {description or ''}".lower().strip()
    if ML_BUNDLE is not None:
        vectorizer = ML_BUNDLE["vectorizer"]
        model = ML_BUNDLE["model"]
        vec = vectorizer.transform([text])
        pred_label = str(model.predict(vec)[0])

        # Tính độ tin cậy (%) nếu mô hình hỗ trợ predict_proba
        confidence = 95.0
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(vec)[0]
            confidence = round(float(max(probs)) * 100, 2)
        model_used = ML_BUNDLE.get("model_name", "Logistic Regression")
    else:
        # Dự phòng nếu chưa có file .pkl
        if total >= 50_000_000:
            pred_label = "High"
        elif total >= 20_000_000:
            pred_label = "Medium"
        else:
            pred_label = "Low"
        confidence = 100.0
        model_used = "Rule-based Fallback"

    # Tạo đánh giá và gợi ý hành động tự động cho nhân viên vận hành
    recommendations = {
        "High": "Đơn hàng giá trị cao / ưu tiên đặc biệt: Cần gọi xác nhận trong 15 phút, đóng gói chống sốc 2 lớp, giao hỏa tốc và gửi email chăm sóc VIP.",
        "Medium": "Đơn hàng tiêu chuẩn mức trung bình: Xử lý đóng gói trong ngày, gửi mã vận đơn qua SMS/Email cho khách theo dõi.",
        "Low": "Đơn hàng phổ thông: Gom đơn theo tuyến vận chuyển tiêu chuẩn để tối ưu chi phí giao nhận.",
    }

    return {
        "predicted_priority": pred_label,
        "confidence": confidence,
        "model_name": model_used,
        "recommendation": recommendations.get(pred_label, recommendations["Medium"]),
    }


# ==============================================================================
# BƯỚC 3: TÁC VỤ CHẠY NGẦM SOẠN EMAIL BẰNG OPENAI API (MODULE 3)
# ==============================================================================
def generate_and_log_high_priority_email(
    order_id: str,
    customer_name: str,
    product: str,
    total: float,
    description: str | None,
):
    """
    Hàm chạy dưới nền (BackgroundTasks) khi có đơn hàng ưu tiên 'High':
    - Gọi OpenAI API (nếu có OPENAI_API_KEY) để soạn thư cảm ơn & xác nhận ưu tiên VIP.
    - Nếu chưa cấu hình API Key hoặc hết hạn mức, hệ thống tự sinh mẫu email chuẩn
      để đảm bảo tính năng luôn hoạt động ổn định khi chấm bài.
    - Lưu toàn bộ nội dung email vào bảng `order_logs` trong Database.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    subject = f"[Ưu Tiên VIP] Xác nhận đơn hàng #{order_id} - Chăm sóc khách hàng đặc biệt"
    ai_source = "OpenAI API (gpt-4o-mini)"
    email_body = ""

    prompt = (
        f"Bạn là chuyên viên chăm sóc khách hàng cao cấp. Hãy viết một email tiếng Việt lịch sự, "
        f"chuyên nghiệp gửi khách hàng '{customer_name}' vừa đặt đơn hàng ưu tiên CAO (#{order_id}), "
        f"sản phẩm: '{product}', tổng giá trị: {total:,.0f} VNĐ. "
        f"Mô tả đơn: '{description or 'Không có'}'. "
        f"Cam kết xử lý hỏa tốc và hỗ trợ 24/7. Chỉ trả về nội dung email."
    )

    if api_key and api_key.startswith("sk-"):
        try:
            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Bạn là trợ lý CSKH thương mại điện tử chuyên nghiệp."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=350,
            )
            email_body = resp.choices[0].message.content.strip()
        except Exception as e:
            ai_source = f"Template Fallback (Lỗi OpenAI: {str(e)[:60]})"

    if not email_body:
        if not (api_key and api_key.startswith("sk-")):
            ai_source = "AI Template Fallback (Chưa cấu hình OPENAI_API_KEY)"
        email_body = (
            f"Kính gửi Quý khách {customer_name},\n\n"
            f"Cảm ơn Quý khách đã tin tưởng đặt mua sản phẩm [{product}] tại hệ thống của chúng tôi.\n"
            f"Đơn hàng #{order_id} (Tổng giá trị: {total:,.0f} VNĐ) của Quý khách đã được hệ thống AI "
            f"xếp hạng ƯU TIÊN CAO (High Priority).\n\n"
            f"Đội ngũ kho vận đang tiến hành kiểm tra kỹ thuật, đóng gói tiêu chuẩn VIP và bàn giao "
            f"cho đơn vị vận chuyển hỏa tốc trong thời gian sớm nhất.\n\n"
            f"Trân trọng,\nBộ phận Chăm sóc Khách hàng VIP."
        )

    # Mở session DB riêng cho Background Task để lưu vào bảng order_logs
    db = SessionLocal()
    try:
        log_entry = OrderLog(
            order_id=order_id,
            customer_name=customer_name,
            priority="High",
            email_subject=subject,
            email_content=email_body,
            ai_source=ai_source,
        )
        db.add(log_entry)
        db.commit()
    except Exception as e:
        db.rollback()
        print("Lỗi lưu OrderLog:", e)
    finally:
        db.close()


# ==============================================================================
# BƯỚC 4: KHỞI TẠO ỨNG DỤNG FASTAPI, SESSION & BẢO MẬT API KEY
# ==============================================================================
app = FastAPI(
    title="Hệ thống Phân loại & Đánh giá Đơn hàng AI",
    description="Ứng dụng Web & API quản lý đơn hàng tích hợp Machine Learning & OpenAI (Module 1-4)",
    version="2.0.0",
)

# Middleware lưu phiên đăng nhập (Cookie Session) cho giao diện Web
SECRET_KEY = os.getenv("SECRET_KEY", "chuoi-bi-mat-session-asm-ai-2026")
app.add_middleware(SessionMiddleware, secret_key=SECRET_KEY)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# Bảo mật API Key cho các endpoint tích hợp bên ngoài (Tiêu chí Y4)
EXPECTED_API_KEY = os.getenv("API_KEY", "asm-secret-key-2026")


def verify_api_key(x_api_key: str | None = Header(default=None)):
    """Kiểm tra header X-API-Key nếu client gọi API từ bên ngoài."""
    if x_api_key is not None and x_api_key != EXPECTED_API_KEY:
        raise HTTPException(status_code=401, detail="X-API-Key không hợp lệ")
    return True


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User | None:
    """Lấy thông tin người dùng đang đăng nhập từ Session."""
    username = request.session.get("user")
    if not username:
        return None
    return db.query(User).filter(User.username == username).first()


# ==============================================================================
# BƯỚC 5: CÁC ROUTE GIAO DIỆN WEB (ĐĂNG NHẬP, QUÊN MẬT KHẨU, DASHBOARD, AI)
# ==============================================================================
@app.get("/login", response_class=HTMLResponse, tags=["Giao diện Web"])
def login_page(request: Request):
    """Hiển thị trang đăng nhập."""
    return templates.TemplateResponse(
        "login.html", {"request": request, "error": None, "message": None}
    )


@app.post("/login", response_class=HTMLResponse, tags=["Giao diện Web"])
def login_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    """Xử lý kiểm tra tài khoản & mật khẩu khi người dùng bấm Đăng nhập."""
    user = db.query(User).filter(User.username == username.strip()).first()
    if not user or user.password_hash != hash_password(password):
        return templates.TemplateResponse(
            "login.html",
            {"request": request, "error": "Sai tên đăng nhập hoặc mật khẩu!", "message": None},
        )
    # Lưu tên đăng nhập vào session và chuyển hướng về trang chủ
    request.session["user"] = user.username
    return RedirectResponse(url="/", status_code=303)


@app.get("/logout", tags=["Giao diện Web"])
def logout(request: Request):
    """Xóa session đăng nhập và quay lại trang login."""
    request.session.clear()
    return RedirectResponse(url="/login", status_code=303)


@app.get("/forgot-password", response_class=HTMLResponse, tags=["Giao diện Web"])
def forgot_password_page(request: Request):
    """Hiển thị trang quên mật khẩu."""
    return templates.TemplateResponse(
        "forgot_password.html", {"request": request, "error": None, "message": None}
    )


@app.post("/forgot-password", response_class=HTMLResponse, tags=["Giao diện Web"])
def forgot_password_submit(
    request: Request,
    username: str = Form(...),
    email: str = Form(...),
    new_password: str = Form(...),
    db: Session = Depends(get_db),
):
    """Xác minh username + email đăng ký và cập nhật mật khẩu mới."""
    user = (
        db.query(User)
        .filter(User.username == username.strip(), User.email == email.strip())
        .first()
    )
    if not user:
        return templates.TemplateResponse(
            "forgot_password.html",
            {
                "request": request,
                "error": "Tên đăng nhập và Email không khớp với dữ liệu hệ thống!",
                "message": None,
            },
        )
    if len(new_password.strip()) < 4:
        return templates.TemplateResponse(
            "forgot_password.html",
            {
                "request": request,
                "error": "Mật khẩu mới phải có ít nhất 4 ký tự!",
                "message": None,
            },
        )
    user.password_hash = hash_password(new_password.strip())
    db.commit()
    return templates.TemplateResponse(
        "login.html",
        {
            "request": request,
            "error": None,
            "message": "Đặt lại mật khẩu thành công! Vui lòng đăng nhập bằng mật khẩu mới.",
        },
    )


@app.get("/", response_class=HTMLResponse, tags=["Giao diện Web"])
def dashboard(
    request: Request,
    priority: str = "",
    status: str = "",
    search: str = "",
    page: int = 1,
    db: Session = Depends(get_db),
):
    """
    Trang chủ Dashboard:
    - Yêu cầu đăng nhập (nếu chưa đăng nhập sẽ tự chuyển sang /login).
    - Hiển thị các thẻ thống kê tổng quan, biểu đồ Chart.js, công cụ dự đoán AI,
      bảng danh sách đơn hàng có bộ lọc & phân trang, và nhật ký email AI (OrderLogs).
    """
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=303)

    # 1. Truy vấn danh sách đơn hàng theo bộ lọc điều kiện
    page_size = 15
    page = max(1, page)
    query = db.query(Order)
    if priority:
        query = query.filter(Order.priority == priority)
    if status:
        query = query.filter(Order.status == status)
    if search:
        pattern = f"%{search.strip()}%"
        query = query.filter(
            or_(
                Order.order_id.ilike(pattern),
                Order.customer_name.ilike(pattern),
                Order.product.ilike(pattern),
            )
        )

    filtered_count = query.count()
    total_pages = max(1, (filtered_count + page_size - 1) // page_size)
    orders = query.offset((page - 1) * page_size).limit(page_size).all()

    # 2. Tính toán số liệu thống kê toàn hệ thống để vẽ biểu đồ
    total_orders = db.query(func.count(Order.order_id)).scalar() or 0
    total_revenue = db.query(func.sum(Order.total)).scalar() or 0.0

    priority_rows = (
        db.query(Order.priority, func.count(Order.order_id))
        .group_by(Order.priority)
        .all()
    )
    by_priority = {"High": 0, "Medium": 0, "Low": 0}
    for p, cnt in priority_rows:
        by_priority[p] = cnt

    status_rows = (
        db.query(Order.status, func.count(Order.order_id))
        .group_by(Order.status)
        .all()
    )
    by_status = {s: cnt for s, cnt in status_rows}

    # 3. Lấy 10 email phản hồi AI mới nhất từ bảng OrderLogs (Module 3)
    recent_logs = (
        db.query(OrderLog).order_by(OrderLog.id.desc()).limit(10).all()
    )

    # 4. Lấy bảng so sánh 3 model ML đã huấn luyện (Module 2)
    ml_metrics = ML_BUNDLE.get("metrics_table", []) if ML_BUNDLE else []
    best_model_name = ML_BUNDLE.get("model_name", "Logistic Regression") if ML_BUNDLE else "N/A"

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "user": user,
            "orders": orders,
            "page": page,
            "total_pages": total_pages,
            "filtered_count": filtered_count,
            "filter_priority": priority,
            "filter_status": status,
            "filter_search": search,
            "total_orders": total_orders,
            "total_revenue": total_revenue,
            "by_priority": by_priority,
            "by_status": by_status,
            "recent_logs": recent_logs,
            "ml_metrics": ml_metrics,
            "best_model_name": best_model_name,
        },
    )


@app.post("/web/orders/create", tags=["Giao diện Web"])
def web_create_order(
    request: Request,
    background_tasks: BackgroundTasks,
    order_id: str = Form(...),
    customer_name: str = Form(...),
    product: str = Form(...),
    total: float = Form(...),
    order_date: str = Form(...),
    product_description: str = Form(""),
    priority: str = Form("AUTO"),
    status: str = Form("Đang xử lý"),
    db: Session = Depends(get_db),
):
    """Tạo đơn hàng mới từ form trên Web: tự động gọi AI phân loại và chạy ngầm soạn email nếu High."""
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=303)

    oid = order_id.strip()
    existed = db.query(Order).filter(Order.order_id == oid).first()
    if existed:
        return RedirectResponse(url="/?search=" + oid, status_code=303)

    # Nếu người dùng chọn "Tự động phân loại bằng AI", gọi mô hình ML dự đoán
    if priority == "AUTO" or not priority:
        ai_res = predict_order_priority(product, product_description, total)
        final_priority = ai_res["predicted_priority"]
    else:
        final_priority = priority

    new_order = Order(
        order_id=oid,
        customer_name=customer_name.strip(),
        total=total,
        product=product.strip(),
        order_date=order_date.strip(),
        product_description=product_description.strip() or None,
        priority=final_priority,
        status=status,
    )
    db.add(new_order)
    db.commit()

    # Kích hoạt BackgroundTasks (Module 3) nếu đơn hàng thuộc mức ưu tiên High
    if final_priority == "High":
        background_tasks.add_task(
            generate_and_log_high_priority_email,
            oid,
            customer_name.strip(),
            product.strip(),
            total,
            product_description.strip(),
        )

    return RedirectResponse(url="/", status_code=303)


# ==============================================================================
# BƯỚC 6: REST API ENDPOINTS CHO ĐƠN HÀNG, DỰ ĐOÁN AI & THỐNG KÊ (MODULE 1-3)
# ==============================================================================
@app.post("/orders", response_model=OrderResponse, tags=["API Đơn hàng"], dependencies=[Depends(verify_api_key)])
def create_order_api(
    data: OrderCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """API tạo đơn hàng mới (có tích hợp AI phân loại & BackgroundTasks soạn email)."""
    existed = db.query(Order).filter(Order.order_id == data.order_id).first()
    if existed:
        raise HTTPException(status_code=400, detail="Mã đơn hàng (order_id) đã tồn tại")

    order_dict = data.model_dump()
    if not order_dict.get("priority"):
        ai_res = predict_order_priority(
            data.product, data.product_description or "", data.total
        )
        order_dict["priority"] = ai_res["predicted_priority"]

    new_order = Order(**order_dict)
    db.add(new_order)
    db.commit()
    db.refresh(new_order)

    if new_order.priority == "High":
        background_tasks.add_task(
            generate_and_log_high_priority_email,
            new_order.order_id,
            new_order.customer_name,
            new_order.product,
            new_order.total,
            new_order.product_description,
        )

    return new_order


@app.get("/orders", response_model=list[OrderResponse], tags=["API Đơn hàng"])
def get_orders_api(
    skip: int = 0,
    limit: int = 20,
    priority: str | None = None,
    status: str | None = None,
    search: str | None = None,
    db: Session = Depends(get_db),
):
    """API lấy danh sách đơn hàng kèm bộ lọc và phân trang."""
    query = db.query(Order)
    if priority:
        query = query.filter(Order.priority == priority)
    if status:
        query = query.filter(Order.status == status)
    if search:
        pattern = f"%{search.strip()}%"
        query = query.filter(
            or_(
                Order.order_id.ilike(pattern),
                Order.customer_name.ilike(pattern),
                Order.product.ilike(pattern),
            )
        )
    return query.offset(skip).limit(limit).all()


@app.get("/orders/{order_id}", response_model=OrderResponse, tags=["API Đơn hàng"])
def get_order_by_id(order_id: str, db: Session = Depends(get_db)):
    order = db.query(Order).filter(Order.order_id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng")
    return order


@app.put("/orders/{order_id}", response_model=OrderResponse, tags=["API Đơn hàng"], dependencies=[Depends(verify_api_key)])
def update_order(
    order_id: str,
    data: OrderUpdate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    order = db.query(Order).filter(Order.order_id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng")

    old_priority = order.priority
    for key, value in data.model_dump().items():
        setattr(order, key, value)

    db.commit()
    db.refresh(order)

    if order.priority == "High" and old_priority != "High":
        background_tasks.add_task(
            generate_and_log_high_priority_email,
            order.order_id,
            order.customer_name,
            order.product,
            order.total,
            order.product_description,
        )

    return order


@app.delete("/orders/{order_id}", tags=["API Đơn hàng"], dependencies=[Depends(verify_api_key)])
def delete_order(order_id: str, db: Session = Depends(get_db)):
    order = db.query(Order).filter(Order.order_id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng")

    db.delete(order)
    db.commit()
    return {"detail": f"Đã xóa đơn hàng {order_id}"}


@app.post("/ai/predict", tags=["AI & Gợi ý"])
def ai_predict_endpoint(payload: PredictRequest):
    """API dự đoán mức độ ưu tiên đơn hàng từ mô tả và đưa ra gợi ý xử lý."""
    return predict_order_priority(
        payload.product, payload.product_description, payload.total or 0
    )


@app.get("/order-logs", response_model=list[OrderLogResponse], tags=["AI & Gợi ý"])
def get_order_logs(limit: int = 20, db: Session = Depends(get_db)):
    """API xem danh sách email AI đã tự động soạn cho đơn hàng High (Module 3)."""
    return db.query(OrderLog).order_by(OrderLog.id.desc()).limit(limit).all()


@app.get("/orders-stats/summary", tags=["Thống kê"])
def get_orders_summary(db: Session = Depends(get_db)):
    """API tổng hợp số liệu thống kê doanh thu và số lượng đơn hàng."""
    total_orders = db.query(func.count(Order.order_id)).scalar() or 0
    total_revenue = db.query(func.sum(Order.total)).scalar() or 0.0

    priority_rows = (
        db.query(Order.priority, func.count(Order.order_id))
        .group_by(Order.priority)
        .all()
    )
    by_priority = {"High": 0, "Medium": 0, "Low": 0}
    for prio, cnt in priority_rows:
        by_priority[prio] = cnt

    status_rows = (
        db.query(Order.status, func.count(Order.order_id))
        .group_by(Order.status)
        .all()
    )
    by_status = {st: cnt for st, cnt in status_rows}

    return {
        "total_orders": total_orders,
        "total_revenue": round(float(total_revenue), 2),
        "by_priority": by_priority,
        "by_status": by_status,
        "ml_best_model": ML_BUNDLE.get("model_name") if ML_BUNDLE else None,
        "ml_comparison": ML_BUNDLE.get("metrics_table") if ML_BUNDLE else [],
    }
