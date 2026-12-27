"""Explicit calibrated-camera input contract for direct InstantMesh NeRF stage."""
import hashlib
from pathlib import Path
import re

UPSTREAM="https://github.com/TencentARC/InstantMesh.git"
UPSTREAM_COMMIT="08822c52fdc399b93ea00e4fa9e596344ed52ccc"
MODEL_REPO="TencentARC/InstantMesh"
MODEL_REVISION="478476440a2fcd64a2db9fcddc7a358fa443b295"
MODEL_FILE="instant_nerf_base.ckpt"
MODEL_SHA256="bcbfff8be8545f8206110f432afddedfb4311abc1146b843ab2bdb6678f8d9c9"
DINO_REVISION="f010b0593df30cda23c40c5fb62811f21e53f5ec"
# Upstream InstantMesh camera_util.get_zero123plus_input_cameras, run.py stage 2.
CAMERAS=((30,20),(90,-10),(150,20),(210,-10),(270,20),(330,-10))
RADIUS=4.0
FOV=30.0
MAX_INPUT_BYTES=32*1024*1024
MAX_PIXELS=32_000_000

def selected_indices(count):
    if count==6:
        return (0,1,2,3,4,5)
    if count==4:
        return (0,2,4,5)
    raise ValueError("InstantMesh supports exactly 6 views or the official 4-view subset")

def camera_manifest(count):
    return [{"slot":i+1,"name":f"view{i+1:02d}.png","azimuth":CAMERAS[i][0],"elevation":CAMERAS[i][1],
             "radius":RADIUS,"fov":FOV} for i in selected_indices(count)]

def validate_names(names,count):
    expected=set(i+1 for i in selected_indices(count))
    result={}
    for name in names:
        if not isinstance(name,str) or Path(name).name!=name:
            raise ValueError("Use simple canonical image filenames, no nested path.")
        match=re.fullmatch(r"view(0[1-6])\.(png|jpe?g|webp)",name.lower())
        if not match:
            raise ValueError("Use view01.png etc. according to the camera table, not arbitrary pose images.")
        slot=int(match.group(1))
        if slot in result:
            raise ValueError(f"Duplicate camera slot {slot}")
        result[slot]=name
    if set(result)!=expected:
        raise ValueError(f"Expected slots {sorted(expected)}, got {sorted(result)}")
    return [result[i+1] for i in selected_indices(count)]

def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for page in iter(lambda:f.read(1024*1024),b""):
            digest.update(page)
    return digest.hexdigest()

def validate_gpu(total_free_gib,capability):
    if capability<7 or total_free_gib<8:
        raise RuntimeError("Direct NeRF-base preview needs CUDA SM70+ and at least 8 GiB currently free (conservative, not benchmark). No CPU/cloud fallback.")
