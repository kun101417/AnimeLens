"""Build a slim (~1.5 GB) production cloud deployment archive without raw training images."""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DIST = ROOT / "dist"


def add_path(tf: tarfile.TarFile, src: Path, arcname: str) -> None:
    if not src.exists():
        return
    if src.is_file():
        tf.add(src, arcname=arcname)
        return
    for p in sorted(src.rglob("*")):
        if "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo"}:
            continue
        if p.is_file():
            tf.add(p, arcname=f"{arcname}/{p.relative_to(src).as_posix()}")


def main() -> None:
    DIST.mkdir(parents=True, exist_ok=True)
    gver = json.loads((DATA / "gallery/current.json").read_text(encoding="utf-8"))["version"]
    cver = json.loads((DATA / "classifier/current.json").read_text(encoding="utf-8"))["version"]

    out = DIST / "animelens-cloud-deploy.tar.gz"
    cloud_compose = (
        "services:\n"
        "  animelens:\n"
        "    build: .\n"
        "    ports:\n"
        "      - \"8765:8765\"\n"
        "    volumes:\n"
        "      - ./data:/app/data\n"
        "    restart: unless-stopped\n"
    )
    deploy_readme = (
        "# AnimeLens 云服务器一键部署说明\n\n"
        "## 服务器建议配置\n"
        "- 系统：Ubuntu 22.04 / 24.04（或 Debian 12）\n"
        "- 规格：**4核 8G 内存**（最低 2核 4G + 4G Swap），硬盘 ≥ 20 GB\n"
        "- 开放安全组/防火墙端口：`8765`（如绑定域名配 HTTPS 再开放 `80`、`443`）\n\n"
        "## 部署步骤\n"
        "```bash\n"
        "# 1. 解压上传的精简部署包\n"
        "mkdir -p ~/animelens && tar -xzf animelens-cloud-deploy.tar.gz -C ~/animelens\n"
        "cd ~/animelens\n\n"
        "# 2. 安装 Docker（如尚未安装）\n"
        "curl -fsSL https://get.docker.com | sh\n\n"
        "# 3. 构建并后台启动\n"
        "docker compose up -d --build\n\n"
        "# 4. 查看运行日志\n"
        "docker compose logs -f\n"
        "```\n\n"
        "启动完成后访问：`http://你的服务器公网IP:8765`\n"
    )

    tmp_compose = DIST / "_cloud_compose.yaml"
    tmp_readme = DIST / "_DEPLOY_CLOUD.md"
    tmp_compose.write_text(cloud_compose, encoding="utf-8")
    tmp_readme.write_text(deploy_readme, encoding="utf-8")

    try:
        with tarfile.open(out, "w:gz", compresslevel=1) as tf:
            for name in ("Dockerfile", "requirements.txt", ".dockerignore"):
                add_path(tf, ROOT / name, name)
            tf.add(tmp_compose, arcname="compose.yaml")
            tf.add(tmp_readme, arcname="DEPLOY_CLOUD.md")
            add_path(tf, ROOT / "backend", "backend")
            add_path(tf, ROOT / "frontend", "frontend")

            # Essential runtime data only (no raw data/images/)
            for rel in (
                "animelens.sqlite3",
                "collection_policy.json",
                "collection_status.json",
                "dataset_goal_status.json",
                "job_status.json",
                "gallery/current.json",
                "classifier/current.json",
            ):
                add_path(tf, DATA / rel, f"data/{rel}")

            add_path(tf, DATA / "models", "data/models")
            add_path(tf, DATA / "gallery" / gver, f"data/gallery/{gver}")
            add_path(tf, DATA / "classifier" / cver, f"data/classifier/{cver}")
            add_path(tf, DATA / "examples", "data/examples")
            add_path(tf, DATA / "reports", "data/reports")
    finally:
        tmp_compose.unlink(missing_ok=True)
        tmp_readme.unlink(missing_ok=True)

    size_mb = out.stat().st_size / 1048576
    print(f"Built {out} ({size_mb:.1f} MB) | gallery={gver} | classifier={cver}")


if __name__ == "__main__":
    main()
