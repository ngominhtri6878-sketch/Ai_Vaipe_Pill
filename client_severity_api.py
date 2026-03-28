"""
Client gọi API Severity AEOLUS từ ứng dụng Python (tenthuoc.py, ung_dung_web.py).
Sau khi nhận diện thuốc, gửi tên thuốc qua API để lấy mức độ nguy hiểm realtime.
"""

import urllib.request
import urllib.error
import json
import os

API_URL = os.environ.get("SEVERITY_API_URL", "http://localhost:3001")


def tra_cuu_muc_do(ten_thuoc: str) -> dict | None:
    """
    Gọi API Severity, trả về mức độ nguy hiểm từ AEOLUS.
    
    Args:
        ten_thuoc: Tên thuốc vừa nhận diện (vd: "Paracetamol", "Amoxicillin")
    
    Returns:
        {"drug": str, "severity": int, "level_name": str, "source": str}
        hoặc None nếu API không khả dụng
    """
    try:
        body = json.dumps({"drug": ten_thuoc}).encode("utf-8")
        req = urllib.request.Request(
            f"{API_URL}/api/severity",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            return json.loads(resp.read().decode())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
        return None


# Ví dụ tích hợp vào phan_tich_ai():
#
# def phan_tich_ai(duong_dan):
#     ten_thuoc = ...  # từ ePillID / mô hình nhận diện
#     severity_info = tra_cuu_muc_do(ten_thuoc)
#     if severity_info:
#         muc_do = severity_info["severity"]
#         ten_muc_do = severity_info["level_name"]
#     else:
#         muc_do = 1  # Mặc định trung bình nếu API lỗi
#         ten_muc_do = "Trung bình (Grade 2)"
#     return {"muc_do": muc_do, "ten_muc_do": ten_muc_do, ...}


if __name__ == "__main__":
    # Test
    for thuoc in ["Paracetamol", "Amoxicillin", "ThuocKhongCo"]:
        kq = tra_cuu_muc_do(thuoc)
        print(f"{thuoc}: {kq}")
