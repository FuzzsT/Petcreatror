"""GLB contract checks for static inputs and actual skeletal dance outputs."""
import json
import math
import struct
from pathlib import Path

DANCE_CLIPS=("Idle","Slender","Glowstick","Chill","Groove","Energy","Air")
MOTION_CLIPS=("Wave","Jump","Fly","Glide","Walk","Run","Sit","Sleep","Stretch","Play","Sniff")
CLIPS=DANCE_CLIPS+MOTION_CLIPS
REQUIRED={
    "Wave":{"upper_arm.R","forearm.R","hand.R"},
    "Jump":{"thigh.L","thigh.R","shin.L","shin.R"},
    "Fly":{"upper_arm.L","upper_arm.R","shin.L","shin.R"},
    "Glide":{"upper_arm.L","upper_arm.R","head"},
    "Walk":{"thigh.L","thigh.R","forearm.L","forearm.R"},
    "Run":{"thigh.L","thigh.R","forearm.L","forearm.R"},
    "Sit":{"thigh.L","thigh.R","shin.L","shin.R"},
    "Sleep":{"head","chest"},
    "Stretch":{"upper_arm.L","upper_arm.R","spine"},
    "Play":{"upper_arm.L","upper_arm.R","shin.L","shin.R"},
    "Sniff":{"neck","head","chest"},
}
MAX_BYTES=128*1024*1024

def read_glb(path):
    path=Path(path)
    size=path.stat().st_size
    if not 20<=size<=MAX_BYTES:
        raise ValueError("GLB must be 20 bytes–128 MiB")
    raw=path.read_bytes()
    magic,version,total=struct.unpack_from("<4sII",raw)
    if magic!=b"glTF" or version!=2 or total!=len(raw):
        raise ValueError("Invalid GLB v2 header")
    chunks={}
    off=12
    while off<len(raw):
        if off+8>len(raw):
            raise ValueError("Truncated chunk")
        length,kind=struct.unpack_from("<II",raw,off)
        off+=8
        if length%4 or off+length>len(raw) or kind in chunks:
            raise ValueError("Invalid GLB chunk")
        chunks[kind]=raw[off:off+length]
        off+=length
    doc=json.loads(chunks[0x4e4f534a])
    for entry in doc.get("buffers",[])+doc.get("images",[]):
        uri=entry.get("uri")
        if uri is not None and (not isinstance(uri,str) or not uri.startswith("data:")):
            raise ValueError("External resources are not accepted")
    return doc,chunks.get(0x004e4942,b"")

def validate_static(path):
    doc,_=read_glb(path)
    if doc.get("skins") or doc.get("animations"):
        raise ValueError("Use an unrigged static source GLB; existing skin/animations are not replaced.")
    if doc.get("extensionsRequired"):
        raise ValueError("Required glTF extensions are not supported by this template workflow.")
    if not any("POSITION" in p.get("attributes",{}) for mesh in doc.get("meshes",[]) for p in mesh.get("primitives",[])):
        raise ValueError("No mesh geometry")
    return doc

def float_vectors(doc,bin_data,index):
    acc=doc["accessors"][index]
    if acc.get("componentType")!=5126 or acc.get("sparse"):
        raise ValueError("Expected ordinary float animation accessor")
    width={"VEC3":3,"VEC4":4,"SCALAR":1}[acc["type"]]
    view=doc["bufferViews"][acc["bufferView"]]
    if view.get("buffer",0)!=0:
        raise ValueError("Expected embedded animation buffer")
    start=view.get("byteOffset",0)+acc.get("byteOffset",0)
    stride=view.get("byteStride",4*width)
    count=acc["count"]
    end=start+(count-1)*stride+4*width
    if count<1 or stride<4*width or start<0 or end>min(len(bin_data),view.get("byteOffset",0)+view["byteLength"]):
        raise ValueError("Truncated animation accessor")
    values=[struct.unpack_from("<"+"f"*width,bin_data,start+i*stride) for i in range(count)]
    if not all(math.isfinite(x) for v in values for x in v):
        raise ValueError("Non-finite animation values")
    return values

def varying(values,path):
    first=values[0]
    if path=="rotation":
        def unit(v):
            norm=math.sqrt(sum(x*x for x in v))
            if norm<1e-8:
                raise ValueError("Zero quaternion")
            return [x/norm for x in v]
        a=unit(first)
        return any(1-abs(sum(x*y for x,y in zip(a,unit(v))))>1e-5 for v in values[1:])
    return any(max(abs(x-y) for x,y in zip(first,v))>1e-4 for v in values[1:])

def validate_dance(path):
    doc,bin_data=read_glb(path)
    skins=doc.get("skins",[])
    joint_ids={j for skin in skins for j in skin.get("joints",[])}
    if len(joint_ids)<15:
        raise ValueError("Output has no substantial skeleton")
    if not any("skin" in node and "mesh" in node and
        any({"POSITION","JOINTS_0","WEIGHTS_0"}<=set(p.get("attributes",{}))
            for p in doc["meshes"][node["mesh"]].get("primitives",[]))
        for node in doc.get("nodes",[])):
        raise ValueError("No skinned mesh with joint indices and weights")
    animations=doc.get("animations",[])
    if {a.get("name") for a in animations}!=set(CLIPS) or len(animations)!=len(CLIPS):
        raise ValueError("Unexpected dance clip names: "+str([a.get("name") for a in animations]))
    report={}
    translations={}
    durations={}
    for animation in animations:
        moved=set(); translated=set(); duration=0.
        for channel in animation["channels"]:
            target=channel["target"]
            field=target["path"]
            if field=="weights":
                raise ValueError("Morph animation is not part of this rig")
            sampler=animation["samplers"][channel["sampler"]]
            values=float_vectors(doc,bin_data,sampler["output"])
            duration=max(duration,float_vectors(doc,bin_data,sampler["input"])[-1][0])
            if not varying(values,field):
                continue
            node_name=doc["nodes"][target["node"]].get("name","")
            if target["node"] not in joint_ids:
                raise ValueError("Animation moves an object instead of a joint")
            if field=="translation" and animation["name"]=="Jump" and node_name=="hips":
                translated.add(node_name);continue
            if field!="rotation": raise ValueError("Unexpected joint transform: "+field)
            moved.add(node_name)
        name=animation["name"]
        required=REQUIRED.get(name,{"forearm.L","forearm.R","shin.L","shin.R"})
        if not required<=moved or (name in DANCE_CLIPS and len(moved)<6):
            raise ValueError("Clip lacks independent designated joint rotations: "+name)
        if name=="Jump" and "hips" not in translated:
            raise ValueError("Jump lacks actual hips vertical motion")
        report[name]=sorted(moved);translations[name]=sorted(translated);durations[name]=round(duration,4)
    joint_names={doc["nodes"][j].get("name","") for j in joint_ids}
    for side in ("L","R"):
        if "wing."+side in joint_names and "wing."+side not in report["Fly"]:
            raise ValueError("Wing exists but Fly does not articulate it")
    return {"skins":len(skins),"joints":len(joint_ids),"clips":report,"translations":translations,
            "duration_seconds":durations,"geometry":"skinned 3D mesh","bytes":Path(path).stat().st_size}
