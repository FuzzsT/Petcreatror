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


def grid_ranges(resolution,chunk_size):
    """Bound the GPU-side query size; flattened C-order XYZ grid."""
    if type(resolution) is not int or resolution<2 or type(chunk_size) is not int or chunk_size<1:
        raise ValueError("Invalid grid resolution/chunk size")
    return ((start,min(start+chunk_size,resolution**3)) for start in range(0,resolution**3,chunk_size))

def grid_positions(start,end,resolution,radius):
    import numpy as np
    # Match upstream meshgrid(indexing="ij"), without allocating R^3 XYZ.
    ijk=np.arange(start,end,dtype=np.int64)
    axis=np.linspace(0,1,resolution,dtype=np.float32)
    positions=np.stack((axis[ijk//(resolution*resolution)],axis[(ijk//resolution)%resolution],axis[ijk%resolution]),axis=-1)
    return positions*(2*radius)-radius

def mesh_from_density(density,resolution,radius,threshold=25.0):
    import numpy as np
    from skimage.measure import marching_cubes as extract
    if density.size!=resolution**3 or not np.isfinite(density).all():
        raise ValueError("Invalid density volume")
    if not float(density.min()) < threshold < float(density.max()):
        raise RuntimeError("No surface at reconstruction threshold; try a clear reference image.")
    # Upstream helper reverses the torchmcubes coordinate conversion; skimage
    # already returns the original XYZ axes, so do not swap a second time.
    vertices,faces,_,_=extract(density.reshape((resolution,)*3),level=threshold,
                              gradient_direction="descent",allow_degenerate=False)
    vertices=vertices.astype(np.float32,copy=False)/(resolution-1)
    vertices=vertices*(2*radius)-radius
    return vertices,faces

def srgb_to_linear(values):
    """TripoSR pixel-coded RGB -> linear glTF COLOR_0; only on newly generated mesh."""
    import numpy as np
    if not np.isfinite(values).all(): raise ValueError("Non-finite RGB")
    c=np.clip(values,0,1)
    return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)

def matte_vertex_glb(path):
    """Set explicit nonmetallic PBR for colors, leaving binary geometry untouched."""
    import json,struct
    path=Path(path);raw=path.read_bytes()
    magic,version,total,length,kind=struct.unpack_from("<4sIIII",raw)
    if magic!=b"glTF" or version!=2 or total!=len(raw) or kind!=0x4e4f534a:
        raise ValueError("Invalid generated GLB")
    doc=json.loads(raw[20:20+length])
    materials=doc.setdefault("materials",[])
    index=len(materials)
    materials.append({"name":"TripoSR_Color_Linear_Matte","pbrMetallicRoughness":{
        "baseColorFactor":[1,1,1,1],"metallicFactor":0,"roughnessFactor":.85}})
    count=0
    for mesh in doc.get("meshes",[]):
        for primitive in mesh.get("primitives",[]):
            if "COLOR_0" in primitive.get("attributes",{}):
                primitive["material"]=index;count+=1
    if not count: raise ValueError("Missing vertex color in generated GLB")
    encoded=json.dumps(doc,separators=(",",":")).encode()
    encoded+=b" "*((-len(encoded))%4)
    bin_chunks=raw[20+length:]
    updated=struct.pack("<4sIIII",magic,version,20+len(encoded)+len(bin_chunks),len(encoded),kind)+encoded+bin_chunks
    temp=path.with_suffix(".tmp")
    temp.write_bytes(updated);temp.replace(path)

def extract_mesh_chunked(model,scene_code,resolution,chunk_size,threshold=25.0):
    import numpy as np
    import torch
    import trimesh
    radius=float(model.renderer.cfg.radius)
    device=scene_code.device
    density=np.empty(resolution**3,dtype=np.float32)
    print(f"Density grid: {resolution}³, GPU query batch ≤ {chunk_size:,}; CPU volume {density.nbytes/2**20:.0f} MiB",flush=True)
    progress=-1
    with torch.inference_mode():
        for start,end in grid_ranges(resolution,chunk_size):
            query=torch.from_numpy(grid_positions(start,end,resolution,radius)).to(device)
            values=model.renderer.query_triplane(model.decoder,query,scene_code)
            density[start:end]=values["density_act"].reshape(-1).float().cpu().numpy()
            del query,values
            percent=end*100//density.size
            if percent//10!=progress:
                progress=percent//10
                print(f"Density {percent}%",flush=True)
        print("CPU marching cubes...",flush=True)
        vertices,faces=mesh_from_density(density,resolution,radius,threshold)
        del density
        color=np.empty((len(vertices),3),dtype=np.float32)
        print(f"Surface: {len(vertices):,} vertices; GPU vertex color queries",flush=True)
        progress=-1
        for start in range(0,len(vertices),chunk_size):
            end=min(start+chunk_size,len(vertices))
            query=torch.from_numpy(np.ascontiguousarray(vertices[start:end])).to(device)
            values=model.renderer.query_triplane(model.decoder,query,scene_code)
            color[start:end]=values["color"].reshape(-1,3).float().cpu().numpy()
            del query,values
            percent=end*100//len(vertices)
            if percent//25!=progress:
                progress=percent//25
                print(f"Vertex colors {percent}%",flush=True)
    return trimesh.Trimesh(vertices=vertices,faces=faces,vertex_colors=srgb_to_linear(color))

# Official TripoSR tsr.utils.to_gradio_3d_orientation applies Rx(-90°)
# then Ry(+90°): right-handed x-back/y-right/z-up -> glTF y-up.
# Equivalent exact orthogonal matrix (no scaling, no reflection).
TRIPOSR_GLTF_TRANSFORM=(
    (0,-1,0,0),
    (0,0,1,0),
    (-1,0,0,0),
    (0,0,0,1),
)

def orient_triposr_glb(mesh):
    mesh.apply_transform(TRIPOSR_GLTF_TRANSFORM)
    return mesh

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--upstream",required=True)
    parser.add_argument("--out")
    parser.add_argument("--resolution",type=int,default=256)
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--query-chunk",type=int,default=65536)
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
    if not args.images or not args.out or args.resolution not in (128,192,256,384,512) or not 4096<=args.query_chunk<=262144:
        parser.error("Provide images, output directory and supported resolution")
    out=Path(args.out)
    print("Loading TripoSR weights (first start may download them)...",flush=True)
    model=TSR.from_pretrained("stabilityai/TripoSR",config_name="config.yaml",weight_name="model.ckpt")
    model.renderer.set_chunk_size(4096)
    model.to("cuda:0").eval()
    print("TripoSR model loaded on CUDA",flush=True)
    session=None
    for i,source in enumerate(args.images):
        print(f"Reference {i+1}/{len(args.images)}: {Path(source).name}",flush=True)
        with Image.open(source) as im:
            image=im.convert("RGBA")
        if image.getextrema()[3][0]==255:
            if session is None:
                print("Preparing foreground removal on CPU...",flush=True)
                session=rembg.new_session(providers=["CPUExecutionProvider"])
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
        print("Encoding reference on CUDA...",flush=True)
        with torch.inference_mode():
            codes=model([image],device="cuda:0")
            mesh=extract_mesh_chunked(model,codes[0],args.resolution,args.query_chunk)
        if not len(mesh.faces): raise RuntimeError("Empty reconstructed surface")
        mesh.fix_normals()
        orient_triposr_glb(mesh)
        mesh.export(dest/"mesh.glb")
        matte_vertex_glb(dest/"mesh.glb")
        print("Vertex colors: sRGB decoded to linear; matte non-metallic PBR",flush=True)
        print("GLB coordinate system: Y-up (official TripoSR viewer orientation)",flush=True)
        del codes,mesh
        torch.cuda.empty_cache()
        print("Saved",dest/"mesh.glb",flush=True)

if __name__=="__main__":
    main()
