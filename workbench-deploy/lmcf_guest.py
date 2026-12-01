"""Fixed LMCF-Net job interface for an authenticated workspace."""
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse


def install(app, root):
    job = root / "lmcf"
    job.mkdir(exist_ok=True)
    source = Path(__file__).resolve().with_name("lmcf-source")
    lock = threading.Lock()
    process = None

    @app.get("/api/lmcf/page", response_class=HTMLResponse)
    def page():
        return """<!doctype html><meta charset=utf-8><title>LMCF-Net</title>
<h1>LMCF-Net 视线训练</h1><p>请上传获准使用的 ZIP。每份上限 16 GiB。</p>
<label>Gaze360 <input id=gaze type=file accept=.zip></label>
<label>MPIIFaceGaze <input id=mpii type=file accept=.zip></label>
<button id=start>上传并开始一轮训练</button>
<a href=checkpoint>下载权重</a><pre id=status></pre>
<script>
const statusBox=document.querySelector('#status');
const button=document.querySelector('#start');
button.onclick=async()=>{
 button.disabled=true;
 try {
  for(const id of ['gaze','mpii']){
   const file=document.getElementById(id).files[0];
   if(!file) throw Error('请选择两份 ZIP');
   statusBox.textContent='正在上传 '+id;
   const r=await fetch('data/'+id,{method:'PUT',body:file});
   if(!r.ok) throw Error(await r.text());
  }
  const r=await fetch('start',{method:'POST'});
  statusBox.textContent=await r.text();
 }catch(e){statusBox.textContent=String(e)}
 finally{button.disabled=false;}
};
setInterval(async()=>{if(!button.disabled){const r=await fetch('status');statusBox.textContent=await r.text()}},5000);
</script>"""

    @app.put("/api/lmcf/data/{kind}")
    async def upload(kind: str, request: Request):
        if kind not in {"gaze", "mpii"}:
            raise HTTPException(404)
        target = job / kind
        if target.exists():
            return {"ready": kind}
        stage = job / (kind + ".upload")
        try:
            stage.mkdir()
        except FileExistsError:
            raise HTTPException(409, "An upload is already in progress")
        try:
            archive = stage / "upload.zip"
            size = 0
            with archive.open("xb") as stream:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > 16 << 30:
                        raise HTTPException(413, "ZIP too large")
                    stream.write(chunk)
            unpacked = stage / "data"
            unpacked.mkdir()
            with zipfile.ZipFile(archive) as bundle:
                files = bundle.infolist()
                if len(files) > 500_000 or sum(f.file_size for f in files) > min(32 << 30, shutil.disk_usage(job).free):
                    raise HTTPException(413, "Dataset exceeds extraction limit")
                for member in files:
                    destination = (unpacked / member.filename).resolve()
                    if not destination.is_relative_to(unpacked) or ":" in member.filename:
                        raise HTTPException(400, "Invalid ZIP path")
                    if member.is_dir():
                        continue
                    if destination.suffix.lower() not in {".jpg", ".jpeg", ".png", ".label", ".txt"}:
                        continue
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(member) as src, destination.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
            candidates = [unpacked, *(p for p in unpacked.iterdir() if p.is_dir())]
            marker = "Label/train.label" if kind == "gaze" else "p00/p00.txt"
            ready = next((p for p in candidates if (p / marker).is_file()), None)
            if ready is None:
                raise HTTPException(400, "Expected dataset layout not found")
            ready.rename(target)
            return {"ready": kind}
        except (OSError, zipfile.BadZipFile) as exc:
            raise HTTPException(400, "Could not read ZIP or store dataset") from exc
        finally:
            shutil.rmtree(stage)

    @app.post("/api/lmcf/start")
    def start():
        nonlocal process
        with lock:
            if process is not None and process.poll() is None:
                raise HTTPException(409, "There is already an LMCF-Net task")
            if not all((job / kind).is_dir() for kind in ("gaze", "mpii")):
                raise HTTPException(400, "Upload both datasets first")
            with (job / "train.log").open("wb") as log:
                process = subprocess.Popen([
                    sys.executable, "-u", str(source / "run.py"), "pipeline",
                    "--gaze360", str(job / "gaze"), "--mpii", str(job / "mpii"),
                    "--output", str(job / "run"), "--epochs", "1", "--device", "cpu",
                    "--workers", "0", "--batch-size", "1", "--eval-batch-size", "1",
                ], stdout=log, stderr=subprocess.STDOUT, cwd=source)
            return {"state": "started"}

    @app.get("/api/lmcf/status")
    def status():
        log = job / "train.log"
        tail = ""
        if log.is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 4096))
                tail = stream.read().decode(errors="replace")
        return {"exit_code": process.poll() if process else None, "log": tail}

    @app.get("/api/lmcf/checkpoint")
    def checkpoint():
        path = job / "run" / "best.pt"
        if not path.is_file():
            raise HTTPException(404, "No checkpoint yet")
        return FileResponse(path, filename="lmcf-best.pt")
