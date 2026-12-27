"""Gradio UI: private local session, model preview and downloads."""
from pathlib import Path
import json
import argparse
import gradio as gr
from core import generate_batch, gpu_profile, choose_backend

def build_app(backend="triposr",allow_remote=False):
    def generate(refs, resolution, seed, faces, texture, steps):
        try:
            result=generate_batch(refs,Path("outputs"),backend,seed=int(seed),resolution=resolution,
                                  faces=int(faces),texture=int(texture),steps=int(steps),allow_remote=allow_remote)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc
        paths=[item["glb"] for item in result]
        return gr.update(choices=paths,value=paths[0]),paths[0],paths,json.dumps(result,indent=2)
    with gr.Blocks(title="PetCreator 3D") as demo:
        gr.Markdown("# PetCreator 3D\nBackend: "+backend+" · independent candidates, no automatic rig")
        if backend=="trellis-space": gr.Markdown("Remote mode: selected images are sent to the public Microsoft Space.")
        with gr.Row():
            with gr.Column():
                refs=gr.File(label="References (1–8)",file_count="multiple",file_types=["image"],type="filepath")
                resolution=gr.Radio(["512","1024","1536"],value="512",label="Resolution / quality")
                seed=gr.Number(value=42,precision=0,label="TRELLIS seed")
                faces=gr.Slider(10000,500000,value=150000,step=10000,label="TRELLIS polygon target")
                texture=gr.Radio([1024,2048,4096],value=1024,label="TRELLIS texture size")
                steps=gr.Slider(1,50,value=12,step=1,label="TRELLIS sampling steps")
                button=gr.Button("Generate 3D",variant="primary")
            with gr.Column():
                selected=gr.Dropdown(label="Candidate",choices=[])
                preview=gr.Model3D(label="3D preview")
                downloads=gr.File(label="GLB downloads",file_count="multiple")
                report=gr.Code(language="json",label="Model metadata")
        button.click(generate,[refs,resolution,seed,faces,texture,steps],[selected,preview,downloads,report],concurrency_limit=1)
        selected.change(lambda x:x,selected,preview)
    return demo

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--backend",default="auto");p.add_argument("--allow-remote",action="store_true")
    args=p.parse_args();g=gpu_profile()
    backend=choose_backend(args.backend,g["cuda"],g["vram"],g["capability"],args.allow_remote)
    build_app(backend,args.allow_remote).queue(default_concurrency_limit=1).launch(share=False)
