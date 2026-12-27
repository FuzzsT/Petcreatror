"""Local avatar pipeline helpers: explicit input choices, child logs and honest export status."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

MAX_FILE=64*1024*1024
MAX_BUNDLE=256*1024*1024
IMAGE_EXT={".jpg",".jpeg",".png",".webp",".tiff",".tif"}
CLIP_EXT={".webm"}
TARGETS=("amberwing","vtuber-prep","vrchat-prep")

def checked_upload(uploaded, directory):
    if not 1<=len(uploaded)<=8:
        raise ValueError("Choose 1–8 files.")
    if sum(map(len,uploaded.values()))>MAX_BUNDLE:
        raise ValueError("Combined upload exceeds 256 MiB.")
    paths=[]
    names=set()
    for name,data in uploaded.items():
        p=Path(name)
        if p.name!=name or "\\" in name or name.casefold() in names:
            raise ValueError("Unsafe or duplicate upload name")
        names.add(name.casefold())
        limit=128*1024*1024 if p.suffix.lower()==".glb" else MAX_FILE
        if not data or len(data)>limit or p.suffix.lower() not in IMAGE_EXT|CLIP_EXT|{".glb"}:
            raise ValueError("Unsupported file or size: "+name)
        out=Path(directory)/name
        out.write_bytes(data); paths.append(out)
    if any(p.suffix.lower()==".glb" for p in paths) and len(paths)!=1:
        raise ValueError("Upload either one GLB OR image/video references, never mix.")
    return paths

def logged(cmd,cwd,log):
    """Show child output and retain a bounded error tail, even in Colab."""
    from collections import deque
    log=Path(log); log.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONUNBUFFERED="1")
    done=threading.Event()
    last=[time.monotonic()]
    tail=deque(maxlen=32)
    with log.open("w",encoding="utf-8") as file:
        proc=subprocess.Popen([str(x) for x in cmd],cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",bufsize=1)
        def heartbeat():
            while not done.wait(15):
                age=time.monotonic()-last[0]
                if age>=15 and proc.poll() is None:
                    print(f"Worker działa; ostatni komunikat {int(age)} s temu.",flush=True)
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        try:
            for line in proc.stdout:
                last[0]=time.monotonic()
                file.write(line);file.flush();print(line,end="",flush=True);tail.append(line.rstrip()[:1000])
            rc=proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill();proc.wait()
            done.set();thread.join(timeout=1)
            proc.stdout.close()
    if rc!=0:
        raise RuntimeError(f"Worker exit {rc}; log: {log}\n"+"\n".join(tail))

def normalize(path,dest,frame_seconds=0.0,tiff_page=0,calibrated=False):
    from PIL import Image,ImageOps
    path,dest=Path(path),Path(dest)
    source=path
    tmp=None
    if path.suffix.lower()==".webm":
        if not math.isfinite(frame_seconds) or not 0<=frame_seconds<=3600:
            raise ValueError("Frame time must be in 0–3600 s.")
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg is required for WebM frames.")
        tmp=dest.with_name(dest.stem+".frame.png")
        result=subprocess.run(["ffmpeg","-v","error","-nostdin","-ss",str(frame_seconds),"-i",str(path),"-map","0:v:0","-frames:v","1","-vf","scale=2048:2048:force_original_aspect_ratio=decrease","-y",str(tmp)],capture_output=True,text=True,timeout=60)
        if result.returncode or not tmp.is_file():
            raise ValueError("WebM frame unavailable: "+result.stderr[-2000:])
        source=tmp
    try:
        with Image.open(source) as im:
            if im.width*im.height>32_000_000: raise ValueError("Image too large (32 megapixels).")
            if path.suffix.lower() in {".tif",".tiff"}:
                if not 0<=tiff_page<getattr(im,"n_frames",1): raise ValueError("TIFF page unavailable.")
                im.seek(tiff_page)
                if im.width*im.height>32_000_000: raise ValueError("TIFF page too large.")
            elif getattr(im,"n_frames",1)>1:
                raise ValueError("Animated image: use a still frame or WebM.")
            im=ImageOps.exif_transpose(im).convert("RGBA")
            if calibrated and (im.width!=im.height or im.width<320):
                raise ValueError("Calibrated views must be square and >=320px.")
            if not calibrated: im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
            im.save(dest)
    finally:
        if tmp is not None and tmp.exists(): tmp.unlink()
    return dest

def target_report(target):
    if target not in TARGETS: raise ValueError("Unknown export target")
    return {"target":target,"glb":"validated skeletal GLB with seven original clips",
            "editable":"Blender scene with template skin and editable bones",
            "fbx":"interchange file only" if target=="vrchat-prep" else None,
            "readiness":"Amberwing-compatible data contract; desktop host not included or live-tested" if target=="amberwing" else "Manual preparation; not a ready avatar",
            "remaining":([] if target=="amberwing" else ["review skin deformation and proportions","retopology and UV/material cleanup as needed","humanoid bone mapping and pose","facial expression/blink/viseme blendshapes","eye and jaw tracking","VRM export/validation via appropriate Blender add-on" if target=="vtuber-prep" else "Unity humanoid Avatar configuration and VRChat SDK validation; no automatic upload"]),
            "notes":"Template rig; wings and tail not independently rigged. Geometry quality varies with references."}
