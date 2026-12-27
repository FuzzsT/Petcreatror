"""Direct sparse-view InstantMesh NeRF reconstruction; no diffusion or remote inference."""
import argparse
import gc
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import types
from functools import partial

from multiview_contract import (UPSTREAM,UPSTREAM_COMMIT,MODEL_REPO,MODEL_REVISION,MODEL_FILE,
    MODEL_SHA256,DINO_REVISION,MAX_PIXELS,MAX_INPUT_BYTES,selected_indices,camera_manifest,
    validate_names,validate_gpu,sha256_file)

def verified_checkout(path):
    path=Path(path).resolve()
    origin=subprocess.check_output(["git","-C",str(path),"remote","get-url","origin"],text=True).strip()
    commit=subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()
    dirty=subprocess.check_output(["git","-C",str(path),"status","--porcelain","--untracked-files=no"],text=True).strip()
    if origin!=UPSTREAM or commit!=UPSTREAM_COMMIT or dirty:
        raise RuntimeError("Need clean pinned official InstantMesh checkout")
    sys.path.insert(0,str(path))
    return path

def optional_rasterizer_unavailable():
    # Upstream imports this optional texture-rasterization library even for
    # vertex-color NeRF. It is not used in direct forward_planes/forward_points.
    # An explicit unavailable adapter prevents compiling CUDA extensions; any
    # attempt to call the texture-map pathway fails instead of producing fake data.
    if importlib.util.find_spec("nvdiffrast") is not None:
        return
    package=types.ModuleType("nvdiffrast")
    package.__path__=[]
    package.__file__="<optional nvdiffrast disabled for vertex-color mode>"
    mod=types.ModuleType("nvdiffrast.torch")
    mod.__file__=package.__file__
    def disabled(name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise RuntimeError("Texture rasterization is unavailable in direct vertex-color mode.")
    mod.__getattr__=disabled
    package.torch=mod
    sys.modules["nvdiffrast"]=package
    sys.modules["nvdiffrast.torch"]=mod

def import_model(path):
    verified_checkout(path)
    optional_rasterizer_unavailable()
    from src.models.lrm import InstantNeRF
    from src.models.encoder.dino_wrapper import DinoWrapper
    from src.models.encoder.dino import ViTModel
    from src.utils.camera_util import get_zero123plus_input_cameras
    return InstantNeRF,DinoWrapper,ViTModel,get_zero123plus_input_cameras

def load_views(directory,count):
    import numpy as np
    from PIL import Image,ImageOps
    directory=Path(directory)
    names=validate_names([p.name for p in directory.iterdir() if p.is_file()],count)
    arrays=[];report=[]
    hashes=set()
    Image.MAX_IMAGE_PIXELS=MAX_PIXELS
    for name,row in zip(names,camera_manifest(count)):
        source=directory/name
        if source.stat().st_size>MAX_INPUT_BYTES:
            raise ValueError(f"{name}: image exceeds 32 MiB")
        with Image.open(source) as im:
            if im.width*im.height>MAX_PIXELS:
                raise ValueError(f"{name}: image too large")
            im=ImageOps.exif_transpose(im)
            if im.width!=im.height or im.width<320:
                raise ValueError(f"{name}: use a square image of at least 320 pixels. Do not recrop individual views.")
            rgba=im.convert("RGBA")
            white=Image.new("RGBA",rgba.size,"white")
            white.alpha_composite(rgba)
            rgb=white.convert("RGB").resize((320,320),Image.Resampling.LANCZOS)
            data=np.asarray(rgb,dtype=np.uint8)
        border=np.concatenate([data[0],data[-1],data[:,0],data[:,-1]],axis=0)
        if np.mean(np.all(border>=235,axis=1))<.8:
            raise ValueError(f"{name}: subject or non-white background reaches frame border. Use the same centered full-object white/transparent canvas in every calibrated view.")
        import hashlib
        normalized=hashlib.sha256(data.tobytes()).hexdigest()
        if normalized in hashes:
            raise ValueError("Duplicate view pixels are not different calibrated camera views")
        hashes.add(normalized)
        arrays.append(data.astype(np.float32)/255.0)
        report.append(dict(row,input=name,sha256=sha256_file(source)))
    return np.stack(arrays).transpose(0,3,1,2),report

def enable_attention_without_unused_weights(model):
    # The upstream transformer discards attention weights ([0]); request only
    # outputs to let PyTorch choose its memory-efficient SDPA when available.
    for layer in model.transformer.layers:
        for module in (layer.cross_attn,layer.self_attn):
            module.forward=partial(module.forward,need_weights=False)

def query_grid(synthesizer,planes,resolution,chunk,progress=True):
    import numpy as np
    import torch
    # Same [-1,1]^3 x/y/z grid as upstream forward_grid but keep only sigma
    # on CPU. No full 16M-point GPU allocation at resolution=256.
    total=resolution**3
    volume=np.empty(total,dtype=np.float32)
    for begin in range(0,total,chunk):
        end=min(total,begin+chunk)
        index=torch.arange(begin,end,device=planes.device,dtype=torch.int64)
        points=torch.stack((index//(resolution*resolution),(index//resolution)%resolution,index%resolution),dim=-1)
        points=points.to(torch.float32).mul_(2.0/(resolution-1)).sub_(1.0).unsqueeze(0)
        values=synthesizer.forward_points(planes,points,chunk_size=chunk)["sigma"]
        volume[begin:end]=values.reshape(-1).float().cpu().numpy()
        if progress and (begin==0 or end==total or (begin//chunk)%16==0):
            print(f"Density grid: {end}/{total}",flush=True)
    return volume.reshape((resolution,)*3)

def reconstruct(upstream,directory,count,resolution,threshold,chunk,output,confirmed):
    if not confirmed:
        raise ValueError("Confirm SAME neutral pose, calibrated official camera angles, framing and white background; arbitrary poses are NOT merged.")
    if resolution not in (128,192,256) or not 1<=threshold<=30 or chunk not in (16384,32768,65536):
        raise ValueError("Invalid quality, threshold or query chunk")
    output=Path(output).resolve()
    if output.suffix.lower()!=".glb" or output.exists():
        raise ValueError("Choose a fresh .glb output path")
    started=time.perf_counter()
    import numpy as np
    import torch
    import mcubes
    from omegaconf import OmegaConf
    from huggingface_hub import hf_hub_download
    from transformers import ViTConfig,ViTImageProcessor
    from rig_validate import validate_static
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required; no automatic CPU/cloud fallback")
    free,total=torch.cuda.mem_get_info()
    cap=torch.cuda.get_device_capability()[0]
    validate_gpu(free/2**30,cap)
    print("GPU:",torch.cuda.get_device_name(0),"free GiB:",round(free/2**30,2),flush=True)
    images,manifest=load_views(directory,count)
    InstantNeRF,DinoWrapper,ViTModel,get_cameras=import_model(upstream)
    def config_only(name):
        if name!="facebook/dino-vitb16":
            raise ValueError("Unexpected DINO backbone")
        config=ViTConfig.from_pretrained(name,revision=DINO_REVISION)
        processor=ViTImageProcessor.from_pretrained(name,revision=DINO_REVISION)
        # Full official reconstruction checkpoint supplies every parameter;
        # avoid separately downloading/loading the redundant DINO checkpoint.
        return ViTModel(config,add_pooling_layer=False),processor
    DinoWrapper._build_dino=staticmethod(config_only)
    config=OmegaConf.load(Path(upstream)/"configs"/"instant-nerf-base.yaml")
    if config.model_config.target!="src.models.lrm.InstantNeRF":
        raise RuntimeError("Unexpected model architecture")
    print("Downloading verified official NeRF-base checkpoint (no diffusion UNet)",flush=True)
    checkpoint=hf_hub_download(repo_id=MODEL_REPO,filename=MODEL_FILE,revision=MODEL_REVISION)
    if sha256_file(checkpoint)!=MODEL_SHA256:
        raise RuntimeError("Official checkpoint SHA256 mismatch")
    # Deliberately never fall back to unsafe pickle execution.
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    state={k[len("lrm_generator."):]:v for k,v in state["state_dict"].items() if k.startswith("lrm_generator.")}
    if not state:
        raise RuntimeError("Official checkpoint contains no reconstruction parameters")
    model=InstantNeRF(**OmegaConf.to_container(config.model_config.params))
    model.load_state_dict(state,strict=True)
    del state
    gc.collect()
    enable_attention_without_unused_weights(model)
    model=model.eval().to("cuda:0")
    cameras=get_cameras(batch_size=1,radius=4.0,fov=30.0)[:,list(selected_indices(count)),:].to("cuda:0")
    views=torch.from_numpy(images).unsqueeze(0).to("cuda:0")
    if views.shape!=(1,count,3,320,320) or cameras.shape!=(1,count,16):
        raise RuntimeError("Camera/image alignment mismatch")
    torch.cuda.reset_peak_memory_stats()
    print(f"Reconstructing ONE latent from {count} ordered views (no diffusion)",flush=True)
    with torch.inference_mode():
        with torch.autocast(device_type="cuda",dtype=torch.float16):
            planes=model.forward_planes(views,cameras)
        planes=planes.float()
        if not torch.isfinite(planes).all():
            raise RuntimeError("Invalid latent; no GLB produced")
        # No more encoder/transformer work is needed once the shared latent exists.
        del views,cameras,model.encoder,model.transformer
        gc.collect()
        torch.cuda.empty_cache()
        volume=query_grid(model.synthesizer,planes,resolution,chunk)
        if not np.isfinite(volume).all() or not float(volume.min())<threshold<float(volume.max()):
            raise RuntimeError("No valid iso-surface at chosen density threshold; try another calibrated reference set")
        print("Extracting one surface on CPU",flush=True)
        vertices,faces=mcubes.marching_cubes(volume,threshold)
        del volume
        vertices=(vertices/(resolution-1)*2-1).astype(np.float32)
        faces=np.asarray(faces,dtype=np.int64)
        if (len(vertices)<100 or len(faces)<100 or not np.isfinite(vertices).all() or
            min(np.ptp(vertices,axis=0))<1e-4 or faces.min()<0 or faces.max()>=len(vertices)):
            raise RuntimeError("Reconstructed geometry is empty or invalid")
        print("Querying vertex colors in bounded chunks",flush=True)
        colors=[]
        for start in range(0,len(vertices),chunk):
            points=torch.from_numpy(vertices[start:start+chunk]).to("cuda:0").unsqueeze(0)
            rgb=model.synthesizer.forward_points(planes,points,chunk_size=chunk)["rgb"][0].float().cpu().numpy()
            if not np.isfinite(rgb).all():
                raise RuntimeError("Invalid vertex colors")
            colors.append((np.clip(rgb,0,1)*255).astype(np.uint8))
    # Use the official project's vertex-color GLB exporter and orientation.
    from src.utils.mesh_util import save_glb
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_name(output.stem+".partial.glb")
    if temporary.exists():
        raise ValueError("Previous partial output exists; choose a fresh output")
    try:
        save_glb(vertices,faces,np.concatenate(colors),str(temporary))
        doc=validate_static(temporary)
        if len(doc.get("meshes",[]))!=1 or not any("COLOR_0" in p.get("attributes",{}) for p in doc["meshes"][0]["primitives"]):
            raise RuntimeError("Output must be one vertex-colored mesh")
        temporary.replace(output)
    finally:
        if temporary.exists(): temporary.unlink()
    report={"engine":"InstantMesh instant-nerf-base direct stage 2","source_commit":UPSTREAM_COMMIT,
            "model_revision":MODEL_REVISION,"checkpoint_sha256":MODEL_SHA256,
            "input_views":manifest,"joint_reconstruction":True,"model_count":1,"vertices":len(vertices),"faces":len(faces),
            "resolution":resolution,"threshold":threshold,"gpu":torch.cuda.get_device_name(0),
            "peak_allocated_gib":round(torch.cuda.max_memory_allocated()/2**30,3),
            "seconds":round(time.perf_counter()-started,2),
            "limitations":"calibration and same-pose are user-confirmed; vertex colors, static neural prototype, no automatic UV/rig/retopology"}
    output.with_suffix(".json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

def probe_cpu(upstream):
    """Actual upstream tiny model data path; random weights, no model download."""
    import torch
    from transformers import ViTConfig,ViTImageProcessor
    InstantNeRF,DinoWrapper,ViTModel,get_cameras=import_model(upstream)
    def tiny(_):
        return ViTModel(ViTConfig(hidden_size=32,intermediate_size=64,num_hidden_layers=1,
            num_attention_heads=4,image_size=32,patch_size=8),add_pooling_layer=False),ViTImageProcessor()
    DinoWrapper._build_dino=staticmethod(tiny)
    model=InstantNeRF(encoder_feat_dim=32,transformer_dim=32,transformer_layers=1,transformer_heads=4,
                      triplane_low_res=4,triplane_high_res=8,triplane_dim=8,rendering_samples_per_ray=8).eval()
    enable_attention_without_unused_weights(model)
    with torch.inference_mode():
        cameras=get_cameras()[:,list(selected_indices(4)),:]
        planes=model.forward_planes(torch.rand(1,4,3,32,32),cameras)
        assert tuple(planes.shape)==(1,3,8,8,8)
        grid=query_grid(model.synthesizer,planes,8,64,progress=False)
        import numpy as np
        assert grid.shape==(8,8,8) and np.isfinite(grid).all()
        single=model.synthesizer.forward_grid(planes,8)["sigma"].reshape(8,8,8).numpy()
        assert np.allclose(grid,single,rtol=1e-4,atol=1e-5)
    print("PASS: actual upstream CPU tiny model, camera ordering, shared latent and chunked density parity; no pretrained/GPU test")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--upstream",required=True)
    parser.add_argument("--probe-cpu",action="store_true")
    parser.add_argument("--directory")
    parser.add_argument("--views",type=int,choices=[4,6],default=6)
    parser.add_argument("--resolution",type=int,choices=[128,192,256],default=192)
    parser.add_argument("--threshold",type=float,default=10)
    parser.add_argument("--chunk",type=int,choices=[16384,32768,65536],default=32768)
    parser.add_argument("--output")
    parser.add_argument("--confirm-calibrated",action="store_true")
    args=parser.parse_args()
    if args.probe_cpu:
        probe_cpu(args.upstream)
    else:
        if not args.directory or not args.output: parser.error("Provide --directory and --output")
        reconstruct(args.upstream,args.directory,args.views,args.resolution,args.threshold,args.chunk,args.output,args.confirm_calibrated)
