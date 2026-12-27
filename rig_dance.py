"""CPU-only adjustable biped template. Real skin + original joint choreography."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import bpy
from mathutils import Vector, Matrix
from mathutils.kdtree import KDTree
from rig_validate import CLIPS, validate_static, validate_dance

# BPM and independent arm/leg/torso amplitude. These are original motions,
# not reproductions of existing music-video dances or generated audio.
STYLES={
    "Idle": (80,.14,.12,.20),
    "Slender": (116,.85,.85,.70),
    "Glowstick": (128,1.30,.65,.90),
    "Chill": (90,.45,.48,.45),
    "Groove": (110,.85,.90,1.00),
    "Energy": (140,1.20,1.25,1.20),
    "Air": (104,1.38,.68,.80),
}

def settings(args):
    p={k:float(getattr(args,k)) for k in ("shoulder","hip","reach","hand_z","hip_z","shoulder_z","knee_z","neck_z","back_plate")}
    if not (.08<=p["shoulder"]<=.22 and .04<=p["hip"]<=.16 and p["shoulder"]+.08<=p["reach"]<=.62):
        raise ValueError("Shoulder/hip/reach fractions do not describe separated biped limbs.")
    if not (.35<=p["hip_z"]<=.58 and .60<=p["shoulder_z"]<=.78 and .10<=p["knee_z"]<=p["hip_z"]-.10 and
            p["hip_z"]+.02<=p["hand_z"]<=p["shoulder_z"]+.08 and p["shoulder_z"]+.04<=p["neck_z"]<=.90):
        raise ValueError("Invalid standing landmark heights.")
    if not .50<=p["back_plate"]<=1.01:
        raise ValueError("Back plate must be 0.5–1.01 (1.01 disables).")
    return p

def import_meshes(source):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    meshes=[obj for obj in bpy.context.scene.objects if obj.type=="MESH"]
    if not meshes or sum(len(o.data.vertices) for o in meshes)>500_000:
        raise ValueError("Source must contain 1–500,000 mesh vertices.")
    if any(obj.type=="ARMATURE" for obj in bpy.context.scene.objects):
        raise ValueError("Source already contains a rig.")
    # Keep the surface, UVs and vertex colors; bake object transforms only.
    for obj in meshes:
        if obj.data.shape_keys or obj.animation_data:
            raise ValueError("Existing shape keys/animation are not rewritten.")
        if obj.data.users>1:
            obj.data=obj.data.copy()
        matrix=obj.matrix_world.copy()
        obj.parent=None
        obj.matrix_world=Matrix.Identity(4)
        obj.data.transform(matrix)
        obj.data.update()
    return meshes

def template(meshes,p,front):
    vertices=[v.co.copy() for obj in meshes for v in obj.data.vertices]
    if not all(math.isfinite(x) for v in vertices for x in v):
        raise ValueError("Invalid non-finite mesh")
    low=Vector(tuple(min(v[i] for v in vertices) for i in range(3)))
    high=Vector(tuple(max(v[i] for v in vertices) for i in range(3)))
    span=high-low
    h=span.z
    if h<=1e-6 or not .28<=span.x/h<=2.4 or not .07<=span.y/h<=1.2:
        raise ValueError("Mesh not compatible with an upright biped in Blender Z-up; orient in Blender first.")
    cx=(low.x+high.x)/2
    cy=(low.y+high.y)/2
    f=-1 if front=="NEG_Y" else 1
    def point(x,z,y=0):
        return Vector((cx+x*h,cy+f*y*h,low.z+z*h))
    # (name, head, tail, parent). The arm rests in an A/T-pose, not beside the torso.
    bones=[
        ("hips",point(0,p["hip_z"]-.035),point(0,p["hip_z"]+.045),None),
        ("spine",point(0,p["hip_z"]+.045),point(0,p["shoulder_z"]-.10),"hips"),
        ("chest",point(0,p["shoulder_z"]-.10),point(0,p["shoulder_z"]+.03),"spine"),
        ("neck",point(0,p["shoulder_z"]+.03),point(0,p["neck_z"]),"chest"),
        ("head",point(0,p["neck_z"]),point(0,.96),"neck"),
    ]
    landmarks=[]
    for side,sign in (("L",1),("R",-1)):
        shoulder=point(sign*p["shoulder"],p["shoulder_z"])
        elbow=point(sign*(p["shoulder"]+(p["reach"]-p["shoulder"])*.48),(p["shoulder_z"]+p["hand_z"])/2)
        wrist=point(sign*p["reach"],p["hand_z"])
        hand=point(sign*min(.68,p["reach"]+.045),p["hand_z"]-.025)
        hip=point(sign*p["hip"],p["hip_z"])
        knee=point(sign*p["hip"],p["knee_z"],.025)
        ankle=point(sign*p["hip"],.065)
        foot=point(sign*p["hip"],.028,.105)
        bones.extend([
            ("upper_arm."+side,shoulder,elbow,"chest"),("forearm."+side,elbow,wrist,"upper_arm."+side),
            ("hand."+side,wrist,hand,"forearm."+side),
            ("thigh."+side,hip,knee,"hips"),("shin."+side,knee,ankle,"thigh."+side),
            ("foot."+side,ankle,foot,"shin."+side),
        ])
        landmarks.extend((("shoulder."+side,shoulder),("elbow."+side,elbow),("wrist."+side,wrist),
                          ("hip."+side,hip),("knee."+side,knee),("ankle."+side,ankle)))
    kd=KDTree(len(vertices))
    for i,v in enumerate(vertices):
        kd.insert(v,i)
    kd.balance()
    missed=[name for name,position in landmarks if kd.find(position)[2]>.14*h]
    # Require two separately placed feet and arms, not a cropped bust/quadruped.
    feet=[any(abs((v.x-cx)/h-sign*p["hip"])<.085 and (v.z-low.z)/h<.16 for v in vertices) for sign in (-1,1)]
    hands=[any(abs((v.x-cx)/h-sign*p["reach"])<.10 and abs((v.z-low.z)/h-p["hand_z"])<.12 for v in vertices) for sign in (-1,1)]
    if missed or not all(feet) or not all(hands):
        raise ValueError("Landmarks do not fit source geometry. Adjust template or use neutral upright separated-limb A/T-pose. Missing: "+str(missed))
    return bones,low,span,h,cx,cy,f

def named_appendages(meshes,mode):
    """Only explicit separated semantic objects qualify; never guess on fused geometry."""
    if mode=="off": return meshes,{}
    by_name={}
    accepted={"wing.l":"wing.L","wing.r":"wing.R","tail":"tail"}
    body=[]
    for obj in meshes:
        key=accepted.get(obj.name.casefold())
        if key:
            if key in by_name: raise ValueError("Duplicate named appendage: "+key)
            by_name[key]=obj
        else: body.append(obj)
    if bool("wing.L" in by_name)!=bool("wing.R" in by_name):
        raise ValueError("Named wings must be a separated left/right pair; rename incorrectly identified objects or turn appendages off.")
    if not body: raise ValueError("Named appendages need a separate body mesh.")
    return body,by_name

def appendage_bones(named,p,low,h,cx,cy,front):
    # Explicit separate rear meshes. Check location and minimum span before binding.
    result=[]
    for name,obj in named.items():
        vs=[v.co.copy() for v in obj.data.vertices]
        if len(vs)<12: raise ValueError("Appendage lacks geometry: "+name)
        if not all(math.isfinite(x) for v in vs for x in v): raise ValueError("Nonfinite appendage")
        rear=[v for v in vs if front*(v.y-cy)<.025*h]
        if len(rear)<.75*len(vs): raise ValueError("Named appendage is not substantially posterior: "+name)
        if name.startswith("wing."):
            sign=1 if name.endswith(".L") else -1
            if sum(sign*(v.x-cx)>.02*h for v in vs)<.8*len(vs):
                raise ValueError("Wing side/geometry incompatible: "+name)
            root=Vector((cx+sign*.09*h,cy-front*.09*h,low.z+p["shoulder_z"]*h))
            parent="chest"
        else:
            root=Vector((cx,cy-front*.08*h,low.z+p["hip_z"]*h));parent="hips"
        if min((v-root).length for v in vs)>.18*h:
            raise ValueError("Appendage is detached from expected body attachment: "+name)
        tip=max(vs,key=lambda v:(v-root).length_squared)
        if not .12*h<=(tip-root).length<=1.2*h:
            raise ValueError("Appendage span outside expected range: "+name)
        result.append((name,root,tip,parent))
    return result

def bind_appendages(named,rig):
    for name,obj in named.items():
        group=obj.vertex_groups.new(name=name)
        group.add([v.index for v in obj.data.vertices],1.0,"REPLACE")
        obj.parent=rig
        modifier=obj.modifiers.new("Independent appendage","ARMATURE")
        modifier.object=rig;modifier.use_vertex_groups=True

def create_armature(bones,front):
    data=bpy.data.armatures.new("AmberwingSkeleton")
    rig=bpy.data.objects.new("AmberwingRig",data)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active=rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for name,head,tail,parent in bones:
        bone=data.edit_bones.new(name)
        bone.head=head;bone.tail=tail
        if parent:
            bone.parent=data.edit_bones[parent]
        # Local X flexes forward/back; local Z moves the A/T-pose laterally.
        bone.align_roll(Vector((0,front,0)) if not name.startswith("foot.") else Vector((0,0,1)))
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.show_in_front=True
    return rig

def segment_distance2(v,head,tail):
    d=tail-head
    t=max(0.0,min(1.0,(v-head).dot(d)/d.length_squared))
    return (v-head-d*t).length_squared

def bind(meshes,rig,bones,low,span,h,cx,cy,front,p):
    for obj in meshes:
        groups={name:obj.vertex_groups.new(name=name) for name,*_ in bones}
        for v in obj.data.vertices:
            x=(v.co.x-cx)/h;z=(v.co.z-low.z)/h
            rear=.5-front*(v.co.y-cy)/max(span.y,1e-6)
            scores=[]
            for name,a,b,_ in bones:
                d2=segment_distance2(v.co,a,b)/(h*h)
                limb=name.split(".")[0]
                side=1 if name.endswith(".L") else -1 if name.endswith(".R") else 0
                penalty=0.0
                if side and side*x<0:
                    penalty+=.35+abs(x)*2
                if limb in ("upper_arm","forearm","hand"):
                    penalty+=max(0,p["shoulder"]*.72-abs(x))*2
                    penalty+=max(0,p["hip_z"]-.03-z)*2
                    penalty+=max(0,z-p["neck_z"])*2
                    # Keep posterior wing geometry attached to the chest/body.
                    penalty+=max(0,rear-p["back_plate"])*3
                if limb in ("thigh","shin","foot"):
                    penalty+=max(0,z-p["hip_z"]-.04)*3
                    penalty+=max(0,rear-p["back_plate"])*1.5
                if name in ("head","neck"):
                    penalty+=max(0,p["shoulder_z"]-.08-z)*2
                if name in ("spine","chest","neck","head"):
                    penalty+=max(0,p["hip_z"]-.08-z)*3
                scores.append((d2+penalty+.00025,name))
            nearest=sorted(scores)[:4]
            weights=[1/(d*d) for d,_ in nearest]
            total=sum(weights)
            for (_,name),weight in zip(nearest,weights):
                groups[name].add([v.index],weight/total,"REPLACE")
        obj.parent=rig
        modifier=obj.modifiers.new("Amberwing skeletal deformation","ARMATURE")
        modifier.object=rig
        modifier.use_vertex_groups=True
        modifier.use_deform_preserve_volume=True

SECONDS={"Wave":2.4,"Jump":1.15,"Fly":1.25,"Glide":3.0,"Walk":1.2,"Run":.72,
         "Sit":3.2,"Sleep":4.5,"Stretch":2.6,"Play":1.8,"Sniff":2.0}

def mode_rotation(name,bone,t):
    """Original, deliberately distinct limb actions; degrees around bone-local axes."""
    p=2*math.pi*t
    s=math.sin(p); c=math.cos(p); pulse=math.sin(math.pi*t)**2
    sign=1 if bone.endswith(".L") else -1
    k=bone.split(".")[0]
    v=(0,0,0)
    if name in ("Walk","Run"):
        stride=38 if name=="Run" else 23
        if k=="thigh": v=(sign*stride*s,0,0)
        elif k=="shin": v=(stride*1.4*max(0,-sign*s),0,0)
        elif k=="foot": v=(-sign*stride*.4*s,0,0)
        elif k=="upper_arm": v=(-sign*stride*.85*s,0,sign*-15)
        elif k=="forearm": v=(18+stride*.7*max(0,sign*s),0,0)
        elif k in ("spine","chest"): v=(5 if name=="Run" else 1,3*s,4*s)
    elif name=="Wave":
        if bone=="upper_arm.R": v=(8*pulse,0,-45*pulse)
        elif bone=="forearm.R": v=(58*pulse,0,12*pulse*math.sin(4*p))
        elif bone=="hand.R": v=(12*pulse*math.sin(4*p),0,25*pulse*math.sin(4*p))
        elif k=="head": v=(2*pulse,0,-8*pulse)
        elif k=="chest": v=(0,0,3*pulse)
    elif name=="Jump":
        tuck=math.sin(math.pi*t)**2
        if k=="thigh": v=(-38*tuck,0,sign*4*tuck)
        elif k=="shin": v=(65*tuck,0,0)
        elif k=="foot": v=(-20*tuck,0,0)
        elif k=="upper_arm": v=(-32*tuck,0,sign*25*tuck)
        elif k=="forearm": v=(20*tuck,0,0)
        elif k=="chest": v=(12*tuck,0,0)
    elif name in ("Fly","Glide"):
        flap=math.sin(p)*(1 if name=="Fly" else .15)
        if k=="wing": v=(0,15*flap,sign*(30*flap+8))
        elif k=="upper_arm": v=(12+9*flap,0,sign*(18+22*flap))
        elif k=="forearm": v=(22+10*flap,0,sign*5*flap)
        elif k=="thigh": v=(-17+8*flap,0,0)
        elif k=="shin": v=(26+7*flap,0,0)
        elif k=="foot": v=(-12,0,0)
        elif k=="chest": v=(12+3*flap,0,0)
        elif k=="head": v=(-5+4*flap,0,0)
    elif name in ("Sit","Sleep"):
        breath=math.sin(p)
        if k=="thigh": v=(-58+3*breath,0,sign*7)
        elif k=="shin": v=(84+3*breath,0,0)
        elif k=="foot": v=(-20+2*breath,0,0)
        elif k=="upper_arm": v=(10,0,sign*-30)
        elif k=="forearm": v=(38+4*breath,0,0)
        elif k=="chest": v=(15+3*breath if name=="Sleep" else 5+2*breath,0,0)
        elif k=="head": v=(32+4*breath if name=="Sleep" else 2+3*breath,0,8*breath)
    elif name=="Stretch":
        if k=="upper_arm": v=(-12*pulse,0,sign*45*pulse)
        elif k=="forearm": v=(10*pulse,0,0)
        elif k=="spine": v=(-14*pulse,0,0)
        elif k=="head": v=(9*pulse,0,0)
    elif name=="Play":
        if k=="upper_arm": v=(25*sign*s,0,sign*(18+22*s))
        elif k=="forearm": v=(40*pulse,0,sign*12*s)
        elif k=="thigh": v=(-18*pulse,0,sign*5*s)
        elif k=="shin": v=(38*pulse,0,0)
        elif k=="chest": v=(16*pulse,0,8*s)
    elif name=="Sniff":
        if k=="neck": v=(10+7*math.sin(2*p),0,4*s)
        elif k=="head": v=(12+8*math.sin(3*p),0,9*s)
        elif k=="chest": v=(12+5*s,0,0)
        elif k=="upper_arm": v=(8,0,sign*-25)
    if k=="tail":
        v=(6*math.sin(2*p),12*s,0)
    return tuple(math.radians(x) for x in v)

def choreography(name,bone,t):
    if name in SECONDS: return mode_rotation(name,bone,t)
    if bone.startswith("wing."):
        side=1 if bone.endswith(".L") else -1
        return (0,0,math.radians(side*8*math.sin(2*math.pi*t)))
    if bone=="tail": return (0,math.radians(10*math.sin(2*math.pi*t)),0)
    _,arms,legs,body=STYLES[name]
    phase=2*math.pi*t
    s=math.sin
    def wave(n=1,shift=0):
        return s(n*phase+shift)-s(shift)
    sign=1 if bone.endswith(".L") else -1
    local=bone.split(".")[0]
    if local=="hips": values=(3*body*wave(2),2*body*wave(1),4*body*wave(1))
    elif local in ("spine","chest"): values=(5*body*wave(2),3*body*wave(1),7*body*wave(1,.4))
    elif local in ("neck","head"): values=(4*body*wave(2,.2),4*body*wave(1),6*body*wave(1,.8))
    elif local=="upper_arm":
        swing=22*arms*sign*wave(1)
        lift=18*arms*sign*wave(1,.3)
        if name in ("Glowstick","Air"):
            lift+=sign*26*arms*(1-math.cos(phase))/2
        values=(swing,7*arms*wave(2),lift)
    elif local=="forearm":
        bend=36*arms*(max(0,sign*s(phase))**2)+11*arms*(1-math.cos(2*phase))/2
        values=(bend,5*arms*wave(2),sign*8*arms*wave(2))
    elif local=="hand": values=(9*arms*wave(2),5*arms*wave(1),sign*13*arms*wave(2))
    elif local=="thigh": values=(22*legs*sign*wave(1),4*legs*wave(2),6*legs*sign*wave(1))
    elif local=="shin":
        values=(34*legs*(max(0,-sign*s(phase))**2)+4*legs*(1-math.cos(2*phase))/2,0,2*legs*wave(1))
    elif local=="foot": values=(-11*legs*sign*wave(1),0,3*legs*sign*wave(2))
    else: values=(0,0,0)
    return tuple(math.radians(v) for v in values)

def animate(rig,height):
    scene=bpy.context.scene
    scene.render.fps=24
    ad=rig.animation_data_create()
    actions=[]
    for name in CLIPS:
        duration=SECONDS[name] if name in SECONDS else 4*60/STYLES[name][0]
        frames=round(duration*scene.render.fps)
        action=bpy.data.actions.new(name)
        ad.action=action
        keyframes=sorted(set(range(1,frames+1,2))|{frames+1})
        for frame in keyframes:
            t=(frame-1)/frames
            for pb in rig.pose.bones:
                pb.rotation_mode="XYZ"
                pb.rotation_euler=choreography(name,pb.name,t)
                pb.keyframe_insert(data_path="rotation_euler",frame=frame,group=pb.name)
                if pb.name=="hips":
                    # Local Y follows the upright hip bone. Only Jump translates it.
                    rise=height*.19*(math.sin(math.pi*t)**2) if name=="Jump" else 0.
                    pb.location=(0,rise,0)
                    pb.keyframe_insert(data_path="location",frame=frame,group=pb.name)
        actions.append(action)
        ad.action=None
    for action in actions:
        track=ad.nla_tracks.new()
        track.name=action.name
        strip=track.strips.new(action.name,1,action)
        if hasattr(strip,"action_slot") and action.slots:
            strip.action_slot=action.slots[0]
    scene.frame_start=1
    scene.frame_end=max(int(a.frame_range[1]) for a in actions)
    scene.frame_set(1)

def run(args):
    if not args.confirm_neutral:
        raise ValueError("Confirm this is a neutral upright biped A/T-pose with arms/legs separated.")
    source=Path(args.input).resolve()
    dest=Path(args.output).resolve()
    if source==dest or dest.exists() or dest.suffix.lower()!=".glb":
        raise ValueError("Choose a new GLB output path, distinct from the source.")
    validate_static(source)
    original_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    p=settings(args)
    print("Inspecting neutral source and landmarks",flush=True)
    meshes=import_meshes(source)
    body,named=named_appendages(meshes,args.appendages)
    bones,low,span,h,cx,cy,front=template(body,p,args.front)
    extensions=appendage_bones(named,p,low,h,cx,cy,front)
    rig=create_armature(bones+extensions,front)
    print("Binding original mesh vertices to template joints (CPU)",flush=True)
    bind(body,rig,bones,low,span,h,cx,cy,front,p)
    bind_appendages(named,rig)
    print("Independent appendages:",list(named) or "none; fused or unlabeled geometry is not auto-identified",flush=True)
    print("Keyframing original independent limb dances",flush=True)
    animate(rig,h)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes+[rig]:
        obj.select_set(True)
    bpy.context.view_layer.objects.active=rig
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp=dest.with_name(dest.stem+".partial.glb")
    if temp.exists():
        raise ValueError("Temporary output exists; choose a fresh destination.")
    try:
        bpy.ops.export_scene.gltf(filepath=str(temp),export_format="GLB",use_selection=True,
                                  export_animations=True,export_animation_mode="NLA_TRACKS",
                                  export_force_sampling=True,export_skins=True,export_morph=False,
                                  export_cameras=False,export_lights=False)
        report=validate_dance(temp)
        if hashlib.sha256(source.read_bytes()).hexdigest()!=original_hash:
            raise RuntimeError("Source changed during processing")
        temp.replace(dest)
    finally:
        if temp.exists():
            temp.unlink()
    report.update(source_sha256=original_hash,output=str(dest),template=p,front=args.front,
                  independent_appendages=list(named),
                  limitations="approximate biped weights, no automatic AI landmark detection; wing/tail articulation only on checked separately named mesh objects")
    dest.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)
    if args.editable:
        blend=dest.with_suffix('.blend')
        if blend.exists(): raise ValueError('Editable output already exists')
        bpy.ops.wm.save_as_mainfile(filepath=str(blend),compress=True)
        print('Editable Blender scene:',blend,flush=True)
    if args.fbx:
        fbx=dest.with_suffix('.fbx')
        if fbx.exists(): raise ValueError('FBX output already exists')
        bpy.ops.export_scene.fbx(filepath=str(fbx),use_selection=True,object_types={'ARMATURE','MESH'},add_leaf_bones=False,bake_anim=True,bake_anim_use_all_actions=False,bake_anim_use_nla_strips=True,path_mode='COPY',embed_textures=True)
        if not fbx.is_file() or fbx.stat().st_size<100: raise RuntimeError('FBX export incomplete')
        print('FBX exported for manual Unity import:',fbx,flush=True)

def parser():
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--confirm-neutral",action="store_true")
    p.add_argument("--editable",action="store_true",help="Save an editable Blender scene")
    p.add_argument("--fbx",action="store_true",help="Export FBX for manual import (not VRChat certification)")
    p.add_argument("--front",choices=["NEG_Y","POS_Y"],default="NEG_Y")
    p.add_argument("--appendages",choices=["auto-named","off"],default="auto-named",help="Only separate labeled Wing.L/Wing.R/Tail objects are eligible")
    for name,value in (("shoulder",.14),("hip",.09),("reach",.36),("hand-z",.52),("hip-z",.48),
                       ("shoulder-z",.68),("knee-z",.24),("neck-z",.78),("back-plate",.72)):
        p.add_argument("--"+name,type=float,default=value)
    return p

if __name__=="__main__":
    run(parser().parse_args())
