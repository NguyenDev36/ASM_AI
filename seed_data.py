import argparse
import os
import openpyxl
from dotenv import load_dotenv
from sqlalchemy.dialects.postgresql import insert as pg_insert
from database import SessionLocal, engine, Base
from models import Order

load_dotenv()
Base.metadata.create_all(bind=engine)


def parse_float(val, default=0.0):
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    cleaned = str(val).replace(",", "").replace("VNĐ", "").replace("đ", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return default


def infer_priority(total: float, desc: str) -> str:
    low_desc = (desc or "").lower()
    if total >= 50_000_000 or any(k in low_desc for k in ["hỏa tốc", "gấp", "vip", "khẩn", "ưu tiên"]):
        return "High"
    elif total >= 15_000_000:
        return "Medium"
    return "Low"


def seed_orders(limit: int = 10000, batch_size: int = 1000):
    excel_file = "Bo_Du_Lieu_Thuong_Mai_Dien_Tu_Tieng_Viet_100K.xlsx"
    if not os.path.exists(excel_file):
        print(f"Không tìm thấy tệp {excel_file}")
        return

    wb = openpyxl.load_workbook(excel_file, read_only=True)

    # Đọc bảng ánh xạ sản phẩm theo mã đơn hàng từ sheet ChiTietDonHang / SanPham (nếu có)
    products_map = {}
    order_products_map = {}

    for sname in wb.sheetnames:
        low = sname.lower()
        ws = wb[sname]
        hdr = next(ws.iter_rows(min_row=1, max_row=1, values_only=True), ())
        c_map = {str(h).strip().lower(): i for i, h in enumerate(hdr) if h is not None}

        if "sanpham" in low and "chitiet" not in low:
            id_i = c_map.get("masanpham", 0)
            name_i = c_map.get("tensanpham", 1)
            for r in ws.iter_rows(min_row=2, values_only=True):
                if r and len(r) > max(id_i, name_i) and r[id_i] is not None:
                    products_map[str(r[id_i]).strip()] = str(r[name_i] or "Sản phẩm").strip()

    for sname in wb.sheetnames:
        low = sname.lower()
        if "chitiet" in low:
            ws = wb[sname]
            hdr = next(ws.iter_rows(min_row=1, max_row=1, values_only=True), ())
            c_map = {str(h).strip().lower(): i for i, h in enumerate(hdr) if h is not None}
            oid_i = c_map.get("madonhang", 0)
            pid_i = c_map.get("masanpham", 1)
            pname_i = c_map.get("tensanpham")
            for r in ws.iter_rows(min_row=2, values_only=True):
                if r and len(r) > oid_i and r[oid_i] is not None:
                    oid_k = str(r[oid_i]).strip()
                    if oid_k not in order_products_map:
                        if pname_i is not None and len(r) > pname_i and r[pname_i]:
                            order_products_map[oid_k] = str(r[pname_i]).strip()
                        elif len(r) > pid_i and r[pid_i] is not None:
                            pid_k = str(r[pid_i]).strip()
                            order_products_map[oid_k] = products_map.get(pid_k, f"Sản phẩm {pid_k}")

    order_sheet = wb["DonHang"] if "DonHang" in wb.sheetnames else wb[wb.sheetnames[0]]
    header_row = next(order_sheet.iter_rows(min_row=1, max_row=1, values_only=True))
    col_idx = {str(h).strip().lower(): i for i, h in enumerate(header_row) if h is not None}

    def get_col(row, names, default=None):
        for n in names:
            idx = col_idx.get(n)
            if idx is not None and idx < len(row) and row[idx] is not None:
                return row[idx]
        return default

    db = SessionLocal()
    try:
        existing_ids = {row[0] for row in db.query(Order.order_id).all()}
        print(f"Hiện có {len(existing_ids)} đơn hàng trong Database.")

        batch = []
        inserted_total = 0
        scanned = 0

        for row in order_sheet.iter_rows(min_row=2, values_only=True):
            if scanned >= limit:
                break
            scanned += 1

            raw_oid = get_col(row, ["madonhang", "order_id", "ma_don"])
            if raw_oid is None:
                continue

            oid = str(raw_oid).strip()
            if oid in existing_ids:
                continue

            cname = str(get_col(row, ["tenkhachhang", "customer_name"], "Khách hàng")).strip()
            total_val = parse_float(get_col(row, ["tongtienthanhtoan", "tamtinhtienhang", "total"], 0))
            order_date = str(get_col(row, ["ngaydathang", "order_date"], "2026-01-01")).strip()[:20]
            pdesc = str(get_col(row, ["motadonhangchitiet", "product_description"], "")).strip()
            status = str(get_col(row, ["trangthaidonhang", "status"], "Đang xử lý")).strip()
            pname = order_products_map.get(oid) or (pdesc[:60] if pdesc else "Đơn hàng TMĐT")
            priority = infer_priority(total_val, pdesc)

            existing_ids.add(oid)
            batch.append({
                "order_id": oid,
                "customer_name": cname,
                "total": total_val,
                "product": pname,
                "order_date": order_date,
                "product_description": pdesc or None,
                "priority": priority,
                "status": status,
            })

            if len(batch) >= batch_size:
                stmt = pg_insert(Order).values(batch).on_conflict_do_nothing(index_elements=["order_id"])
                db.execute(stmt)
                db.commit()
                inserted_total += len(batch)
                print(f"Đã nạp thêm {inserted_total} đơn hàng...")
                batch.clear()

        if batch:
            stmt = pg_insert(Order).values(batch).on_conflict_do_nothing(index_elements=["order_id"])
            db.execute(stmt)
            db.commit()
            inserted_total += len(batch)

        print(f"Hoàn tất! Đã nạp thêm thành công {inserted_total} đơn hàng mới (Tổng hiện tại: {len(existing_ids)} đơn).")
    except Exception as e:
        db.rollback()
        print("Lỗi khi nạp dữ liệu:", e)
    finally:
        db.close()
        wb.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10000)
    args = parser.parse_args()
    seed_orders(limit=args.limit)