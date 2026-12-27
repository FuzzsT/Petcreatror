"""PetCreator: explicit backend selection and independent reference candidates."""
from pathlib import Path
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid

def choose_backend(requested, cuda, vram, capability, allow_remote=False):
    if requested not in ("auto","triposr","trellis-local","trellis-space"):
        raise ValueError("Unknown backend")
    if requested != "trellis-space" and not cuda:
        raise ValueError("CUDA GPU required. Select GPU runtime and reconnect.")
    suitable = bool(cuda and vram >= 24 and capability >= 8)
    if requested == "auto":
        return "trellis-local" if suitable else "triposr"
    if requested == "trellis-local" and not suitable:
        raise ValueError("TRELLIS.2 requires >=24 GB VRAM and a compatible GPU; select TripoSR instead.")
    if requested == "trellis-space" and not allow_remote:
        raise ValueError("Remote transfer requires explicit opt-in.")
    return requested

def gpu_profile():
    import torch
    cuda = torch.cuda.is_available()
    return dict(cuda=cuda, vram=round(torch.cuda.get_device_properties(0).total_memory/1e9,2) if cuda else 0,
                device="cuda:0" if cuda else "cpu", capability=torch.cuda.get_device_capability(0)[0] if cuda else 0)

def inspect_glb(path):
    path = Path(path)
    with path.open("rb") as f:
        header = f.read(12)
        if len(header)!=12: raise ValueError("Truncated GLB")
        magic,version,total=struct.unpack("<4sII",header)
        if magic!=b"glTF" or version!=2 or total!=path.stat().st_size: raise ValueError("Invalid GLB header")
        chunk=f.read(8)
        if len(chunk)!=8: raise ValueError("Missing JSON chunk")
        length,kind=struct.unpack("<II",chunk)
        if kind!=0x4E4F534A or length>min(32*1024*1024,total-20): raise ValueError("Invalid JSON chunk")
        data=json.loads(f.read(length))
    for entry in data.get("buffers",[])+data.get("images",[]):
        uri=entry.get("uri")
        if uri is not None and (not isinstance(uri,str) or not uri.startswith("data:")):
            raise ValueError("GLB must not reference external resources")
    meshes=data.get("meshes",[])
    if not any("POSITION" in p.get("attributes",{}) for m in meshes for p in m.get("primitives",[])):
        raise ValueError("No 3D geometry")
    return dict(meshes=len(meshes),skin_count=len(data.get("skins",[])),animations=[a.get("name","unnamed") for a in data.get("animations",[])],bytes=total)

def validate_options(resolution, faces, texture, steps, seed, backend=None):
    allowed=("256","512","1024","1536") if backend=="triposr" else ("512","1024","1536")
    if str(resolution) not in allowed: raise ValueError("Invalid resolution for selected backend")
    if not 10000<=int(faces)<=500000: raise ValueError("Faces: 10000–500000")
    if int(texture) not in (1024,2048,4096): raise ValueError("Invalid texture size")
    if not 1<=int(steps)<=50: raise ValueError("Steps: 1–50")
    if not 0<=int(seed)<2**31: raise ValueError("Invalid seed")

def normalize_image(source, destination):
    from PIL import Image, ImageOps
    with Image.open(source) as image:
        if image.width * image.height > 32_000_000: raise ValueError("Image too large")
        image=ImageOps.exif_transpose(image).convert("RGBA")
        image.thumbnail((1024,1024),Image.Resampling.LANCZOS)
        image.save(destination)
    return Path(destination)

def triposr_command(python, base, images, out, resolution, query_chunk=65536):
    return [str(python),str(Path(__file__).with_name("triposr_worker.py")),
            "--upstream",str(base),"--out",str(out),"--resolution",str(resolution),"--query-chunk",str(query_chunk),*map(str,images)]


def triposr_budget(resolution, free_gib):
    """Memory budget uses actual currently free GPU memory, not marketing GB."""
    wanted={"256":128,"512":256,"1024":384,"1536":512}[str(resolution)]
    if free_gib<6:
        raise RuntimeError("TripoSR needs about 6 GiB free GPU memory; free resources or reconnect.")
    cap=192 if free_gib<8 else 256 if free_gib<12 else 512
    chunk=32768 if free_gib<8 else 65536 if free_gib<12 else 131072
    return min(wanted,cap),chunk

def run_generation_logged(args,cwd,log_path):
    """Visible Colab progress and a bounded quiet heartbeat; never fake percent."""
    args=list(map(str,args)); log_path=Path(log_path)
    log_path.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONUNBUFFERED="1")
    done=threading.Event()
    last=[time.monotonic()]
    with log_path.open("w",encoding="utf-8") as log:
        proc=subprocess.Popen(args,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,errors="replace",bufsize=1)
        def heartbeat():
            while not done.wait(15):
                age=time.monotonic()-last[0]
                if age>=15 and proc.poll() is None:
                    print(f"Worker działa, ostatni komunikat {int(age)} s temu (ładowanie/obliczenia).",flush=True)
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        try:
            for line in proc.stdout:
                last[0]=time.monotonic()
                log.write(line);log.flush()
                print(line,end="",flush=True)
            rc=proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill();proc.wait()
            raise
        finally:
            done.set();thread.join(timeout=1)
            if proc.stdout is not None: proc.stdout.close()
    if rc!=0:
        raise RuntimeError(f"TripoSR worker exit {rc}. Log: {log_path}; completed GLBs remain in {log_path.parent}.")

def run_triposr(images, out, resolution, texture, gpu=None):
    base=Path(os.environ.get("PET_TRIPOSR_DIR","/content/TripoSR"))
    if not (base/"tsr"/"system.py").is_file(): raise RuntimeError("Run Colab setup first.")
    python=os.environ.get("PET_TRIPOSR_PYTHON")
    if not python or not Path(python).is_file():
        raise RuntimeError("TripoSR isolated Python missing. Rerun setup.")
    if gpu is None:
        from accelerator import probe_gpu
        gpu=probe_gpu()
    if not gpu["cuda"]:
        raise RuntimeError("CUDA GPU required; CPU neural inference is disabled.")
    mc,chunk=triposr_budget(resolution,gpu["free_gib"])
    print(f"TripoSR: requested quality {resolution}; actual grid {mc}³, query batch {chunk:,}; references {len(images)} (one at a time)",flush=True)
    run_generation_logged(triposr_command(python,base,images,out,mc,chunk),base,out/"generation.log")
    return [out/str(i)/"mesh.glb" for i in range(len(images))]

def run_local_trellis(images, out, seed, resolution, faces, texture, steps):
    base=Path(os.environ.get("PET_TRELLIS_DIR","/content/TRELLIS.2"))
    conda=os.environ.get("PET_TRELLIS_CONDA","conda")
    worker=Path(__file__).with_name("trellis_worker.py")
    subprocess.run([conda,"run","--no-capture-output","-n","pet-trellis","python",str(worker),
                    "--upstream",str(base),"--out",str(out),"--resolution",str(resolution),"--seed",str(seed),
                    "--faces",str(faces),"--texture",str(texture),"--steps",str(steps),*map(str,images)],check=True)
    return [out/f"{i:02d}.glb" for i in range(len(images))]

def run_remote(images, out, seed, resolution, faces, texture, steps):
    from gradio_client import Client, handle_file
    client=Client("microsoft/TRELLIS.2")
    api=client.view_api(return_format="dict")
    endpoints=api.get("named_endpoints",{})
    def endpoint(prefix):
        matches=[name for name in endpoints if name==prefix or name.startswith(prefix+"_")]
        if not matches: raise RuntimeError("Upstream API changed: "+prefix+"; inspect client.view_api().")
        return matches[0]
    prep=endpoint("/preprocess_image")
    gen=endpoint("/generate_glb")
    outputs=[]
    for i,img in enumerate(images):
        processed=client.predict(handle_file(str(img)),api_name=prep)
        if not isinstance(processed,(str,dict)): raise RuntimeError("Unexpected preprocess response")
        if isinstance(processed,dict): processed=processed.get("path") or processed.get("name")
        if not processed: raise RuntimeError("Missing preprocessed image")
        values={"image":handle_file(str(processed)),"seed":int(seed),"resolution":str(resolution),
                "ss_guidance_strength":7.5,"ss_guidance_rescale":0.7,"ss_sampling_steps":int(steps),"ss_rescale_t":5.0,
                "shape_slat_guidance_strength":7.5,"shape_slat_guidance_rescale":0.5,"shape_slat_sampling_steps":int(steps),"shape_slat_rescale_t":3.0,
                "tex_slat_guidance_strength":1.0,"tex_slat_guidance_rescale":0.0,"tex_slat_sampling_steps":int(steps),"tex_slat_rescale_t":3.0,
                "decimation_target":int(faces),"texture_size":int(texture)}
        kwargs={}
        for p in endpoints[gen]["parameters"]:
            key=p["parameter_name"]
            if key in values: kwargs[key]=values[key]
            elif not p.get("parameter_has_default"): raise RuntimeError("Unsupported API parameter: "+key)
        result=client.predict(api_name=gen,**kwargs)
        if isinstance(result,dict): result=result.get("path") or result.get("name")
        if not isinstance(result,str) or not Path(result).is_file(): raise RuntimeError("No downloadable GLB from Space")
        dest=out/f"{i:02d}.glb"
        shutil.copyfile(result,dest); outputs.append(dest)
    return outputs

def generate_batch(paths, output, backend, seed=42, resolution="512", faces=150000, texture=1024, steps=12, allow_remote=False):
    paths=list(paths or [])
    if not 1<=len(paths)<=8: raise ValueError("Select 1–8 reference images.")
    validate_options(resolution,faces,texture,steps,seed,backend=backend)
    if backend not in ("triposr","trellis-local","trellis-space"): raise ValueError("Select a concrete backend.")
    if backend=="trellis-space" and not allow_remote: raise ValueError("Remote transfer not approved.")
    if backend!="trellis-space":
        from accelerator import probe_gpu, select_profile
        g=probe_gpu()
        select_profile(backend,g["cuda"],g["total_gib"],g["free_gib"],g["major"],allow_remote)
    run=Path(output).resolve()/uuid.uuid4().hex; run.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as temp:
        images=[normalize_image(p,Path(temp)/f"{i:02d}.png") for i,p in enumerate(paths)]
        if backend=="triposr": glbs=run_triposr(images,run,resolution,texture,gpu=g)
        elif backend=="trellis-local": glbs=run_local_trellis(images,run,seed,resolution,faces,texture,steps)
        else: glbs=run_remote(images,run,seed,resolution,faces,texture,steps)
    if len(glbs)!=len(paths): raise RuntimeError("Incomplete batch")
    results=[dict(reference=Path(p).name,backend=backend,glb=str(g),**inspect_glb(g)) for p,g in zip(paths,glbs)]
    if backend=="triposr":
        for item in results:
            item["coordinate_system"]="glTF Y-up (official TripoSR viewer orientation)"
    (run/"manifest.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    return results
