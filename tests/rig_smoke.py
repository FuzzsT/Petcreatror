"""Real headless Blender CPU test with an original synthetic upright biped."""
import hashlib
from pathlib import Path
import tempfile
import bpy
from mathutils import Vector
from rig_dance import run,parser
from rig_validate import read_glb,validate_dance,validate_static,CLIPS

def first_color(path):
    import struct
    doc,blob=read_glb(path)
    acc=next(doc["accessors"][p["attributes"]["COLOR_0"]] for m in doc["meshes"] for p in m["primitives"] if "COLOR_0" in p["attributes"])
    view=doc["bufferViews"][acc["bufferView"]]
    code,scale={5126:("f",1),5121:("B",255),5123:("H",65535)}[acc["componentType"]]
    return tuple(x/scale for x in struct.unpack_from("<"+code*3,blob,view.get("byteOffset",0)+acc.get("byteOffset",0)))

def fixture(path,appendages=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    material=bpy.data.materials.new("Original vertex color")
    material.use_nodes=True
    nodes=material.node_tree.nodes
    color=nodes.new("ShaderNodeVertexColor")
    color.layer_name="Col"
    material.node_tree.links.new(color.outputs["Color"],nodes.get("Principled BSDF").inputs["Base Color"])
    objects=[]
    def colorize(obj):
        obj.data.materials.append(material)
        attr=obj.data.color_attributes.new(name="Col",type="FLOAT_COLOR",domain="POINT")
        for data in attr.data:
            data.color=(.9,.25,.07,1)
        obj.data.color_attributes.active_color=attr
        objects.append(obj)
    def ball(pos,scale):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16,ring_count=8,location=pos)
        obj=bpy.context.object;obj.scale=scale
        bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
        colorize(obj)
    def limb(a,b,r):
        a,b=Vector(a),Vector(b)
        bpy.ops.mesh.primitive_cylinder_add(vertices=12,radius=r,depth=(b-a).length,location=(a+b)/2)
        obj=bpy.context.object
        obj.rotation_euler=(b-a).to_track_quat("Z","Y").to_euler()
        colorize(obj)
    ball((0,0,1.22),(.26,.17,.35))
    ball((0,0,.98),(.23,.18,.18))
    ball((0,0,1.75),(.24,.22,.25))
    limb((0,0,1.46),(0,0,1.65),.11)
    for sign in (-1,1):
        limb((sign*.28,0,1.36),(sign*.50,0,1.20),.075)
        limb((sign*.50,0,1.20),(sign*.72,0,1.04),.065)
        ball((sign*.75,0,1.01),(.09,.07,.07))
        limb((sign*.18,0,.96),(sign*.18,-.05,.48),.10)
        limb((sign*.18,-.05,.48),(sign*.18,0,.13),.085)
        ball((sign*.18,-.08,.06),(.115,.16,.06))
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects: obj.select_set(True)
    bpy.context.view_layer.objects.active=objects[0]
    bpy.ops.object.join()
    if appendages:
        for side,sign in (("L",1),("R",-1)):
            ball((sign*.46,.23,1.36),(.27,.07,.19));bpy.context.object.name="Wing."+side
        ball((0,.4,.80),(.10,.24,.14));bpy.context.object.name="Tail"
    bpy.ops.export_scene.gltf(filepath=str(path),export_format="GLB",export_animations=False)
    
if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        source=Path(tmp)/"source.glb";dest=Path(tmp)/"dance.glb"
        fixture(source)
        original=hashlib.sha256(source.read_bytes()).hexdigest()
        doc=validate_static(source)
        assert any("COLOR_0" in p["attributes"] for m in doc["meshes"] for p in m["primitives"])
        run(parser().parse_args(["--input",str(source),"--output",str(dest),"--confirm-neutral","--editable","--fbx"]))
        report=validate_dance(dest)
        assert set(report["clips"])==set(CLIPS)
        out,_=read_glb(dest)
        assert any("COLOR_0" in p["attributes"] for m in out["meshes"] for p in m["primitives"])
        assert max(abs(a-b) for a,b in zip(first_color(source),first_color(dest)))<.02,"Linear vertex colors changed through rig"
        assert hashlib.sha256(source.read_bytes()).hexdigest()==original
        assert dest.with_suffix(".json").exists()
        assert dest.with_suffix(".blend").stat().st_size>100
        assert dest.with_suffix(".fbx").stat().st_size>100
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(dest.with_suffix(".fbx")))
        assert any(o.type=="ARMATURE" and len(o.data.bones)>=15 for o in bpy.context.scene.objects)
        assert any(o.type=="MESH" and any(m.type=="ARMATURE" for m in o.modifiers) for o in bpy.context.scene.objects)
        try:
            run(parser().parse_args(["--input",str(source),"--output",str(source),"--confirm-neutral"]))
        except ValueError:
            pass
        else:
            raise AssertionError("Must refuse overwriting source")
        assert "hips" in report["translations"]["Jump"]
        assert set(("Wave","Jump","Fly","Glide","Walk","Run","Sit","Sleep","Stretch","Play","Sniff"))<=set(report["clips"])
        named_source=Path(tmp)/"named.glb";named_dest=Path(tmp)/"named-rig.glb"
        fixture(named_source,appendages=True)
        run(parser().parse_args(["--input",str(named_source),"--output",str(named_dest),"--confirm-neutral"]))
        extra=validate_dance(named_dest)
        assert {"wing.L","wing.R"}<=set(extra["clips"]["Fly"])
        import json
        assert set(json.loads(named_dest.with_suffix(".json").read_text())["independent_appendages"])=={"wing.L","wing.R","tail"}
        print("PASS: actual 18 skeletal modes, jump hips motion, independent named appendages, preserved vertex colors and source hash.")
