"""Isolated CUDA TripoSR inference; CPU surface extraction avoids native CUDA builds."""
import argparse
import sys
import types
from pathlib import Path

def marching_cubes(volume, level):
    import torch
    from skimage.measure import marching_cubes as extract
    # Upstream helper expects XYZ returned by torchmcubes from a ZYX array,
    # then swaps axes to restore its own grid order.
    verts, faces, _, _ = extract(volume.detach().float().cpu().numpy(), level=level,
                                  gradient_direction="descent", allow_degenerate=False)
    return torch.from_numpy(verts[:, ::-1].copy()).to(volume.device), torch.from_numpy(faces.copy()).long().to(volume.device)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--upstream",required=True)
    parser.add_argument("--out")
    parser.add_argument("--resolution",type=int,default=256)
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("images",nargs="*")
    args=parser.parse_args()
    sys.path.insert(0,str(Path(args.upstream).resolve()))
    import torch
    import numpy as np
    from PIL import Image
    import rembg
    import skimage
    import torchvision
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable inside isolated TripoSR environment")
    # Compatibility adapter confined to this worker, not a system module.
    adapter=types.ModuleType("torchmcubes")
    adapter.marching_cubes=marching_cubes
    sys.modules["torchmcubes"]=adapter
    from tsr.system import TSR
    from tsr.utils import remove_background, resize_foreground
    with torch.inference_mode():
        x=torch.ones((16,16),device="cuda")
        assert (x@x)[0,0].item()==16
        del x
        volume=torch.zeros((8,8,8),device="cuda")
        volume[2:5,2:6,2:4]=1
        verts,faces=marching_cubes(volume,.5)
        assert verts.is_cuda and len(faces)>0
        del volume,verts,faces
    print("Worker CUDA probe PASS:",torch.__version__,torch.cuda.get_device_name(0),flush=True)
    if args.probe:
        return
    if not args.images or not args.out or args.resolution not in (256,384,512):
        parser.error("Provide images, output directory and supported resolution")
    out=Path(args.out)
    model=TSR.from_pretrained("stabilityai/TripoSR",config_name="config.yaml",weight_name="model.ckpt")
    model.renderer.set_chunk_size(4096)
    model.to("cuda:0").eval()
    session=None
    for i,source in enumerate(args.images):
        print(f"Reference {i+1}/{len(args.images)}: {Path(source).name}",flush=True)
        with Image.open(source) as im:
            image=im.convert("RGBA")
        if image.getextrema()[3][0]==255:
            if session is None: session=rembg.new_session()
            image=remove_background(image,session)
        if not image.getchannel("A").getbbox():
            raise ValueError("Reference has no visible foreground")
        image=resize_foreground(image,0.85)
        rgba=np.asarray(image,dtype=np.float32)/255
        rgb=rgba[:,:,:3]*rgba[:,:,3:]+0.5*(1-rgba[:,:,3:])
        image=Image.fromarray((rgb*255).astype(np.uint8))
        dest=out/str(i)
        dest.mkdir(parents=True,exist_ok=True)
        image.save(dest/"input.png")
        with torch.no_grad():
            codes=model([image],device="cuda:0")
            mesh=model.extract_mesh(codes,has_vertex_color=True,resolution=args.resolution)[0]
        if not len(mesh.faces): raise RuntimeError("Empty reconstructed surface")
        mesh.fix_normals()
        mesh.export(dest/"mesh.glb")
        del codes,mesh
        torch.cuda.empty_cache()
        print("Saved",dest/"mesh.glb",flush=True)

if __name__=="__main__":
    main()
