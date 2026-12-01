"""Start one isolated guest workspace on a loopback port."""

import argparse
import base64
import hmac
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--account", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--frontend", type=Path)
    parser.add_argument("--password-file", type=Path)
    parser.add_argument("--paper-training", action="store_true",
                        help="Enable paper training with archives in this account's paper-datasets folder")
    args = parser.parse_args()
    credential = None
    if args.password_file:
        password = args.password_file.read_text(encoding="utf-8").strip()
        if len(password) < 32:
            parser.error("Use a randomly generated password of at least 32 characters")
        credential = "Basic " + base64.b64encode(f"{args.account}:{password}".encode()).decode()
    frontend = args.frontend.resolve() if args.frontend else None
    if frontend and not (frontend / "index.html").is_file():
        parser.error("Frontend build is missing")
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,31}", args.account):
        parser.error("Invalid account name")
    root = (args.storage.resolve() / args.account).resolve()
    project = args.project.resolve()
    if root.parent != args.storage.resolve() or root.is_relative_to(project / "data"):
        parser.error("Guest storage must be separate from the owner workspace")

    for key in list(os.environ):
        if key.startswith("YWA_"):
            del os.environ[key]
    os.environ.update(
        YWA_DATA_DIR=str(root),
        YWA_IMPORT_ROOT=str(root / "imports"),
        YWA_MAX_UPLOAD_MB="50",
        CUDA_VISIBLE_DEVICES="-1",
    )
    sys.path.insert(0, str(project / "backend"))
    os.chdir(project)

    import uvicorn
    from app.main import app
    if args.paper_training:
        from app import paper_training

        os.environ["YWA_PAPER_CPU"] = "1"
        paper_source = (root / "paper-datasets").resolve()
        if paper_source.parent != root:
            parser.error("Paper archives must be inside the guest workspace")
        paper_source.mkdir(parents=True, exist_ok=True)
        paper_training.SOURCE = paper_source
    from starlette.responses import JSONResponse
    from starlette.staticfiles import StaticFiles
    from fastapi import HTTPException, Request

    if args.paper_training:
        from lmcf_guest import install

        install(app, root)
        @app.put("/api/paper-training/uploads/{name}")
        async def upload_paper_archive(name: str, request: Request):
            if name not in {"300W-LP.zip", "AFLW2000-3D.zip"}:
                raise HTTPException(400, "Unsupported head pose archive")
            destination = paper_source / name
            limit = {"300W-LP.zip": 3 << 30, "AFLW2000-3D.zip": 128 << 20}[name]
            size = 0
            with tempfile.NamedTemporaryFile(dir=paper_source, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    async for chunk in request.stream():
                        size += len(chunk)
                        if size > limit:
                            raise HTTPException(413, "Archive exceeds upload limit")
                        stream.write(chunk)
                    stream.close()
                    if not zipfile.is_zipfile(temporary):
                        raise HTTPException(400, "Expected a ZIP archive")
                    try:
                        os.link(temporary, destination)
                    except FileExistsError as exc:
                        raise HTTPException(409, "Archive already exists") from exc
                    return {"name": name, "bytes": size}
                finally:
                    stream.close()
                    temporary.unlink(missing_ok=True)

    @app.middleware("http")
    async def restrict_guest_features(request, call_next):
        if credential is not None and not hmac.compare_digest(
            request.headers.get("authorization", "").encode(), credential.encode()
        ):
            return JSONResponse({"detail": "Authentication required"}, status_code=401,
                                headers={"WWW-Authenticate": 'Basic realm="Training workspace"'})
        path = request.url.path.rstrip("/")
        if path == "/api/system/info" and request.method == "GET":
            return JSONResponse({"name": "YoloWebAgentStarter", "edition": "community",
                                 "auth_enabled": credential is not None,
                                 "task_types": ["detect", "segment", "obb", "classify"],
                                 "import_root": "", "sam": {"model_configured": False,
                                 "box_prompt_available": False, "point_prompt_available": False}})
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            from urllib.parse import urlsplit

            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "Cross-origin write denied"}, status_code=403)
        if frontend and (path == "" or path.startswith("/assets/")) and request.method in {"GET", "HEAD"}:
            return await call_next(request)
        allowed = ("/api/datasets", "/api/images", "/api/training", "/api/models")
        if args.paper_training:
            allowed += ("/api/paper-training", "/api/lmcf")
        if not any(path == prefix or path.startswith(prefix + "/") for prefix in allowed):
            return JSONResponse({"detail": "Unavailable in guest workspaces"}, status_code=404)
        if path.startswith("/api/datasets/") and path.endswith("/images/scan"):
            return JSONResponse({"detail": "Use browser uploads"}, status_code=403)
        return await call_next(request)

    if frontend:
        app.mount("/", StaticFiles(directory=frontend, html=True), name="guest-frontend")
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
