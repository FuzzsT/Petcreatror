"""Setup helpers for GPU notebooks. No automatic remote fallback or public web tunnel."""
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tempfile

from accelerator import configure_environment, probe_gpu, select_profile

ROOT=Path("/content/petcreator-runtime")
SOURCES={
    "triposr": ("https://github.com/VAST-AI-Research/TripoSR.git","107cefdc244c39106fa830359024f6a2f1c78871"),
    "trellis-local": ("https://github.com/microsoft/TRELLIS.2.git","75fbf0183001ed9876c8dbb35de6b68552ee08bd"),
}

def run(args, cwd=None, env=None):
    args=list(map(str,args))
    print("+"," ".join(args),flush=True)
    subprocess.run(args,cwd=cwd,env=env,check=True)

def run_logged(args, name):
    """Retain installer output even when Colab collapses subprocess stderr."""
    args=list(map(str,args))
    log=ROOT/"logs"/(name+".log")
    log.parent.mkdir(parents=True,exist_ok=True)
    print("+"," ".join(args),flush=True)
    with log.open("w",encoding="utf-8") as file:
        with subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",bufsize=1) as proc:
            try:
                for line in proc.stdout:
                    file.write(line)
                    file.flush()
                    print(line,end="",flush=True)
                rc=proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                raise
    if rc:
        raise RuntimeError(f"{name} failed (exit {rc}). Full installer log: {log}")

def triposr_marker(requirements, revision):
    return revision+":py311-cu124-v3:"+hashlib.sha256(requirements.read_bytes()).hexdigest()

def checkout(engine):
    url, revision=SOURCES[engine]
    base=ROOT/engine
    if not base.exists():
        run(["git","clone","--no-checkout",url,base])
    if not (base/".git").exists():
        raise RuntimeError(f"Not a Git checkout: {base}")
    origin=subprocess.check_output(["git","remote","get-url","origin"],cwd=base,text=True).strip()
    if origin!=url:
        raise RuntimeError("Unexpected upstream origin; refusing to run it.")
    run(["git","fetch","origin",revision],cwd=base)
    run(["git","checkout","--detach",revision],cwd=base)
    if engine=="trellis-local":
        run(["git","submodule","update","--init","--recursive"],cwd=base)
    return base

def triposr_environment_command(uv, env_dir):
    return [str(uv),"venv","--python","3.11","--managed-python",str(env_dir)]

def find_uv():
    existing=shutil.which("uv")
    if existing:
        return existing
    bootstrap=ROOT/"uv-bootstrap"
    binary=bootstrap/"bin"/"uv"
    if not binary.is_file():
        run([sys.executable,"-m","pip","install","--target",bootstrap,"uv"])
    if not binary.is_file():
        raise RuntimeError("uv bootstrap did not produce its executable")
    return str(binary)

def triposr(base):
    # New path intentionally ignores partially created Python 3.13 environments.
    env_dir=ROOT/"triposr-py311-cu124-v2"
    python=env_dir/"bin"/"python"
    marker=env_dir/".petcreator-ready"
    uv=find_uv()
    if not python.is_file():
        run(triposr_environment_command(uv,env_dir))
    run([python,"-c","import sys; assert sys.version_info[:2]==(3,11); print(sys.version)"])
    worker=Path(__file__).with_name("triposr_worker.py")
    probe=[python,worker,"--upstream",base,"--probe"]
    requirements=Path(__file__).with_name("requirements-triposr.txt")
    current=triposr_marker(requirements,SOURCES["triposr"][1])
    if not marker.exists() or marker.read_text()!=current or subprocess.run(list(map(str,probe))).returncode:
        run_logged([uv,"pip","install","--python",python,"torch==2.6.0","torchvision==0.21.0","--index-url","https://download.pytorch.org/whl/cu124"],"triposr-torch")
        run_logged([uv,"pip","install","--python",python,"-r",requirements,"--index-url","https://pypi.org/simple"],"triposr-dependencies")
        run_logged([uv,"pip","check","--python",python],"triposr-pip-check")
        run(probe)
        marker.write_text(current)
    os.environ["PET_TRIPOSR_DIR"]=str(base)
    os.environ["PET_TRIPOSR_PYTHON"]=str(python)
    print("TripoSR: CUDA neural inference and density/color queries; CPU marching cubes via scikit-image. No nvcc build.",flush=True)

def isolated_setup_source(source):
    if "/tmp/extensions" not in source:
        raise ValueError("Upstream extension layout changed; inspect setup.sh")
    return source.replace("/tmp/extensions", '"$PET_EXTENSIONS_DIR"')

def trellis(base):
    # Use upstream's isolated Python 3.10 / PyTorch 2.6.0 CUDA 12.4 stack.
    cuda124=Path("/usr/local/cuda-12.4")
    if cuda124.is_dir():
        os.environ["CUDA_HOME"]=str(cuda124)
        os.environ["PATH"]=str(cuda124/"bin")+":"+os.environ["PATH"]
    if not shutil.which("nvcc"):
        raise RuntimeError("CUDA toolkit/nvcc missing. Choose TripoSR or use a runtime with the toolkit.")
    run(["nvcc","--version"])
    conda=shutil.which("conda")
    if not conda:
        installer=ROOT/"miniconda.sh"
        conda_root=ROOT/"miniconda"
        if not (conda_root/"bin"/"conda").is_file():
            run(["wget","-q","https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh","-O",installer])
            run(["bash",installer,"-b","-p",conda_root])
        conda=str(conda_root/"bin"/"conda")
    env_name="pet-trellis"
    prefix=[conda,"run","--no-capture-output","-n",env_name]
    marker=ROOT/"trellis-ready"
    current=SOURCES["trellis-local"][1]
    probe="import torch; from trellis2.pipelines import Trellis2ImageTo3DPipeline; import o_voxel; assert torch.cuda.is_available(); print(torch.__version__,torch.version.cuda)"
    env=dict(os.environ,PYTHONPATH=str(base))
    if not marker.exists() or marker.read_text()!=current or subprocess.run(prefix+["python","-c",probe],cwd=base,env=env).returncode:
        existing=json.loads(subprocess.check_output([conda,"env","list","--json"],text=True))["envs"]
        if not any(Path(p).name==env_name for p in existing):
            run([conda,"create","-y","-n",env_name,"python=3.10"])
        run(prefix+["python","-m","pip","install","torch==2.6.0","torchvision==0.21.0","--index-url","https://download.pytorch.org/whl/cu124"])
        # A previous interrupted install must not leave clone targets behind.
        # Use a private temporary directory; never delete shared /tmp/extensions.
        with tempfile.TemporaryDirectory(prefix="pet-ext-",dir=ROOT) as temp:
            script=Path(temp)/"setup.sh"
            script.write_text(isolated_setup_source((base/"setup.sh").read_text()))
            build_env=dict(os.environ,PET_EXTENSIONS_DIR=str(Path(temp)/"extensions"))
            run(prefix+["bash","-e",str(script),"--basic","--flash-attn","--nvdiffrast","--nvdiffrec","--cumesh","--o-voxel","--flexgemm"],cwd=base,env=build_env)
        run(prefix+["python","-c",probe],cwd=base,env=env)
        marker.write_text(current)
    os.environ["PET_TRELLIS_DIR"]=str(base)
    os.environ["PET_TRELLIS_CONDA"]=str(conda)

def prepare(backend="auto",allow_remote=False):
    configure_environment()
    ROOT.mkdir(parents=True,exist_ok=True)
    g=probe_gpu()
    profile=select_profile(backend,g["cuda"],g["total_gib"],g["free_gib"],g["major"],allow_remote)
    print(json.dumps({"gpu":g,"profile":profile},indent=2),flush=True)
    if g["cuda"] and shutil.which("nvidia-smi"):
        run(["nvidia-smi"])
    if shutil.disk_usage(ROOT).free < (30 if profile["backend"]=="trellis-local" else 8)*2**30:
        raise RuntimeError("Insufficient free disk space for selected engine and model cache.")
    selected=profile["backend"]
    if selected=="triposr":
        triposr(checkout(selected))
    elif selected=="trellis-local":
        trellis(checkout(selected))
    else:
        run([sys.executable,"-m","pip","install","gradio_client>=1.13,<3"])
    print("Setup complete. Generation itself has not yet been verified.",flush=True)
    return g,profile
