"""Conservative GPU selection. Values are GiB, not advertised card sizes."""
import os

def select_profile(requested, cuda, total_gib, free_gib, major, allow_remote=False):
    if requested not in ("auto","triposr","trellis-local","trellis-space"):
        raise ValueError("Unknown backend")
    if requested == "trellis-space":
        if not allow_remote:
            raise RuntimeError("Remote upload requires explicit consent.")
        return dict(backend=requested,profile="remote",resolution="512",faces=150000,texture=1024,steps=12,device="remote")
    if not cuda:
        raise RuntimeError("No CUDA GPU. In Colab: Runtime > Change runtime type > T4 GPU, reconnect and rerun.")
    if free_gib < 6:
        raise RuntimeError("Less than 6 GiB free GPU memory. Restart runtime or free GPU resources.")
    high = total_gib >= 24 and free_gib >= 24 and major >= 8
    if requested == "trellis-local" and not high:
        raise RuntimeError("Local TRELLIS.2: require >=24 GiB free VRAM and SM80+ in this conservative profile. Use TripoSR or a larger GPU.")
    backend = ("trellis-local" if high else "triposr") if requested == "auto" else requested
    if backend == "trellis-local":
        return dict(backend=backend,profile="trellis-quality",resolution="1024" if free_gib>=32 else "512",
                    faces=150000,texture=2048 if free_gib>=32 else 1024,steps=12,device="cuda:0")
    return dict(backend=backend,profile="triposr-low-vram" if free_gib<12 else "triposr-balanced",
                resolution="256" if free_gib<10 else "512",faces=150000,texture=1024,steps=12,device="cuda:0")

def probe_gpu():
    import torch
    if not torch.cuda.is_available():
        return dict(cuda=False,total_gib=0,free_gib=0,major=0,name="CPU",torch=torch.__version__,cuda_version=torch.version.cuda)
    free,total=torch.cuda.mem_get_info(0)
    major,minor=torch.cuda.get_device_capability(0)
    # Execute a real CUDA operation instead of trusting a device label.
    with torch.inference_mode():
        x=torch.ones((128,128),device="cuda:0")
        y=x@x
        if y.device.type!="cuda" or y[0,0].item()!=128:
            raise RuntimeError("CUDA smoke operation failed")
        torch.cuda.synchronize()
        del x,y
    torch.cuda.empty_cache()
    free,total=torch.cuda.mem_get_info(0)
    return dict(cuda=True,total_gib=round(total/2**30,2),free_gib=round(free/2**30,2),
                major=major,minor=minor,name=torch.cuda.get_device_name(0),torch=torch.__version__,cuda_version=torch.version.cuda,
                cuda_smoke="PASS")

def configure_environment():
    os.environ.setdefault("CUDA_MODULE_LOADING","LAZY")
    os.environ.setdefault("MAX_JOBS","2")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
