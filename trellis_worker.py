"""Run in the upstream TRELLIS.2 CUDA environment; one pipeline for the batch."""
import argparse
import os
import sys
import inspect
from pathlib import Path
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
os.environ.setdefault("ATTN_BACKEND","flash_attn")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--upstream",required=True); p.add_argument("--out",required=True)
    p.add_argument("--resolution",choices=["512","1024","1536"],default="512")
    p.add_argument("--seed",type=int,default=42); p.add_argument("--faces",type=int,default=150000)
    p.add_argument("--texture",type=int,default=1024); p.add_argument("--steps",type=int,default=12)
    p.add_argument("images",nargs="+")
    a=p.parse_args()
    sys.path.insert(0,str(Path(a.upstream).resolve()))
    import torch
    from PIL import Image
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    import o_voxel
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    pipe=Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipe.cuda()
    mode={"512":"512","1024":"1024_cascade","1536":"1536_cascade"}[a.resolution]
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    for i,path in enumerate(a.images):
        with Image.open(path) as im, torch.no_grad():
            mesh=pipe.run(im.copy(),seed=a.seed,pipeline_type=mode,
                          sparse_structure_sampler_params={"steps":a.steps},
                          shape_slat_sampler_params={"steps":a.steps},
                          tex_slat_sampler_params={"steps":a.steps})[0]
            mesh.simplify(16777216)
            export=o_voxel.postprocess.to_glb
            signature=inspect.signature(export).parameters
            kwargs=dict(vertices=mesh.vertices,faces=mesh.faces,attr_volume=mesh.attrs,coords=mesh.coords,
                        attr_layout=mesh.layout if hasattr(mesh,"layout") else pipe.pbr_attr_layout,
                        aabb=[[-.5,-.5,-.5],[.5,.5,.5]],decimation_target=a.faces,texture_size=a.texture,
                        remesh=True,remesh_band=1,remesh_project=0)
            if "grid_size" in signature: kwargs["grid_size"]=round(1/mesh.voxel_size)
            else: kwargs["voxel_size"]=mesh.voxel_size
            glb=export(**kwargs)
            glb.export(str(out/f"{i:02d}.glb"))
            del mesh,glb
            torch.cuda.empty_cache()
if __name__=="__main__": main()
