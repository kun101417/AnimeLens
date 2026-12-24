"""复现 /api/recognize 上传校验（办公本包，不启动网站、不装模型、不写数据库）。

复现命令：
    .venv\\Scripts\\python.exe -m pytest -q tests/team_office_upload.py

注意：TestClient 不以 with 上下文使用，因此 app 的 lifespan（db.initialize）
不会执行；主机将最后一项的缺失图库状态显式模拟，避免依赖包内恰好没有模型。
"""
import io

from PIL import Image
from fastapi.testclient import TestClient

from backend.app import app
from backend.vision import NotReadyError
from unittest.mock import patch

client = TestClient(app)


def _png_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (0, 0, 0)).save(buffer, format="PNG")
    return buffer.getvalue()


def _post(name, data, content_type="image/png"):
    return client.post("/api/recognize", files={"file": (name, data, content_type)})


def test_oversize_upload_is_rejected_before_inference():
    """超过 12 MB 的文件在读取阶段即被 413 拒绝，不会进入模型推理。"""
    response = _post("big.png", b"x" * (12 * 1024 * 1024 + 2))
    assert response.status_code == 413


def test_gif_is_rejected_as_unsupported_format():
    """GIF 不在 {PNG,JPEG,WEBP} 白名单内，返回 415 与明确提示。"""
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (0, 0, 0)).save(buffer, format="GIF")
    response = _post("x.gif", buffer.getvalue(), "image/gif")
    assert response.status_code == 415
    assert "JPG、PNG 或 WebP" in response.json()["detail"]


def test_empty_file_is_rejected_as_unreadable():
    """空文件无法被 PIL 解析，返回 415 而不是 500。"""
    response = _post("x.png", b"")
    assert response.status_code == 415


def test_valid_png_passes_image_validation_and_reports_missing_index():
    """合法 PNG 通过格式/尺寸校验；409 仅说明本包没有图片索引与模型。"""
    with patch("backend.app.gallery.recognize", side_effect=NotReadyError("索引尚未建立")):
        response = _post("x.png", _png_bytes())
    assert response.status_code == 409
    assert "索引尚未建立" in response.json()["detail"]
