"""Gradio UI: private local session, model preview and downloads."""
from pathlib import Path
import json
import argparse
import gradio as gr
from core import generate_batch
from accelerator import configure_environment, probe_gpu, select_profile
from colab_ui import quality_choices, check_quality

def build_app(backend="triposr",allow_remote=False,profile=None,gpu=None,output_root="outputs"):
    profile=profile or {"resolution":"512","texture":1024,"profile":backend}
    gpu=gpu or {"name":"Not probed"}
    root=Path(output_root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    levels=quality_choices(backend)
    def generate(refs, resolution, seed, faces, texture, steps, progress=gr.Progress()):
        try:
            check_quality(backend,resolution)
            if not refs or not 1<=len(refs)<=8:
                raise ValueError("Choose 1–8 reference images.")
            progress(0,desc="Starting reconstruction; GPU generation may take several minutes")
            result=generate_batch(refs,root,backend,seed=int(seed),resolution=resolution,
                                  faces=int(faces),texture=int(texture),steps=int(steps),allow_remote=allow_remote)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc
        paths=[str(Path(item["glb"]).resolve()) for item in result]
        if not paths or any(not Path(p).is_relative_to(root) for p in paths):
            raise gr.Error("Invalid output path")
        progress(1,desc="Geometry exported and checked")
        return gr.update(choices=paths,value=paths[0]),paths[0],paths,json.dumps(result,indent=2),paths
    def select_candidate(value,allowed):
        if value is None: return None
        if value not in (allowed or []) or not Path(value).resolve().is_relative_to(root):
            raise gr.Error("Choose a model from your latest run.")
        return value
    with gr.Blocks(title="PetCreator 3D") as demo:
        gr.Markdown("# PetCreator 3D\nBackend: "+backend+" · GPU: "+str(gpu.get("name"))+" · Profile: "+str(profile.get("profile"))+"\n\nIndependent candidates; no automatic rig.")
        if backend=="trellis-space": gr.Markdown("Remote mode: selected images are sent to the public Microsoft Space.")
        if backend=="triposr": gr.Markdown("TripoSR: GPU reconstruction and CPU surface extraction; GLB vertex colors, no automatic skeletal rig. TRELLIS-only controls are hidden.")
        candidate_paths=gr.State([])
        with gr.Row():
            with gr.Column():
                refs=gr.File(label="References (1–8)",file_count="multiple",file_types=["image"],type="filepath")
                resolution=gr.Radio(levels,value=profile["resolution"] if profile["resolution"] in levels else levels[0],label="Resolution / quality (256 = preview)")
                seed=gr.Number(value=42,precision=0,label="TRELLIS seed",visible=backend!="triposr")
                faces=gr.Slider(10000,500000,value=150000,step=10000,label="TRELLIS polygon target",visible=backend!="triposr")
                texture=gr.Radio([1024,2048,4096],value=profile["texture"],label="TRELLIS texture size",visible=backend!="triposr")
                steps=gr.Slider(1,50,value=12,step=1,label="TRELLIS sampling steps",visible=backend!="triposr")
                button=gr.Button("Generate 3D",variant="primary")
            with gr.Column():
                selected=gr.Dropdown(label="Candidate",choices=[])
                preview=gr.Model3D(label="3D preview")
                downloads=gr.File(label="GLB downloads",file_count="multiple")
                report=gr.Code(language="json",label="Model metadata")
        button.click(generate,[refs,resolution,seed,faces,texture,steps],[selected,preview,downloads,report,candidate_paths],concurrency_limit=1)
        selected.change(select_candidate,[selected,candidate_paths],preview)
    return demo

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--backend",default="auto");p.add_argument("--allow-remote",action="store_true")
    args=p.parse_args()
    configure_environment()
    g=probe_gpu()
    profile=select_profile(args.backend,g["cuda"],g["total_gib"],g["free_gib"],g["major"],args.allow_remote)
    print(json.dumps({"gpu":g,"profile":profile},indent=2))
    root=Path("outputs").resolve()
    build_app(profile["backend"],args.allow_remote,profile,g,output_root=root).queue(default_concurrency_limit=1,max_size=6).launch(server_name="127.0.0.1",share=False,allowed_paths=[str(root)],max_file_size="32mb")
