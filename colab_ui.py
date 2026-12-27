"""Opt-in private Colab Studio. Notebook remains the default workflow."""
from dataclasses import dataclass
from pathlib import Path
import html
import socket
import threading
import time
import urllib.request
from urllib.parse import urlsplit
from inspect import signature
import json

FAQ="https://research.google.com/colaboratory/faq.html"

def check_eligible(confirmed):
    if confirmed is not True:
        raise ValueError("Private Studio requires an eligible runtime (paid Colab with positive compute units or your own eligible runtime). Use notebook mode otherwise. See "+FAQ)

def quality_choices(backend):
    from core import validate_options
    levels=["512","1024","1536"]
    if backend=="triposr" and "backend" in signature(validate_options).parameters:
        levels.insert(0,"256")
    return levels

def check_quality(backend,quality):
    if str(quality) not in quality_choices(backend):
        raise ValueError("Unsupported quality for this backend. 256 preview requires the TripoSR memory update.")

def validate_proxy_url(raw):
    if not isinstance(raw,str):
        raise ValueError("Colab did not return a URL")
    p=urlsplit(raw)
    host=p.hostname or ""
    if (p.scheme!="https" or p.username or p.password or p.port not in (None,443)
        or p.query or p.fragment or not (
            host.endswith(".colab.dev") or host.endswith(".colab.googleusercontent.com")
            or host.endswith("-colab.googleusercontent.com")
            or host.endswith(".colab.research.google.com")
        )):
        raise ValueError("Unexpected private Colab proxy address")
    return raw

def get_proxy_url(evaluate,port,sleep=time.sleep):
    """Retry only transient frontend calls; never bypass proxy validation."""
    for attempt in range(3):
        try:
            raw=evaluate(f"google.colab.kernel.proxyPort({port}, {{cache:false}})")
        except Exception as exc:
            if attempt==2:
                raise RuntimeError("Colab did not provide a private proxy; reconnect or use notebook mode.") from exc
            print(f"Colab proxy disconnected, retry {attempt+2}/3",flush=True)
            sleep(attempt+1)
        else:
            return validate_proxy_url(raw)

def bind_loopback():
    listener=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    try:
        listener.bind(("127.0.0.1",0))
        listener.listen(32)
        return listener
    except BaseException:
        listener.close()
        raise

@dataclass
class Studio:
    server: object
    thread: threading.Thread
    listener: socket.socket
    url: str

    def is_running(self):
        return bool(self.thread.is_alive())

    def stop(self):
        self.server.should_exit=True
        self.thread.join(timeout=15)
        if self.thread.is_alive():
            raise RuntimeError("Studio is still finishing requests. Wait and retry; no second server was started.")
        self.listener.close()

    def show(self):
        if not self.is_running():
            raise RuntimeError("Studio has stopped")
        from IPython.display import HTML,display
        display(HTML('<p><a target="_blank" rel="noopener noreferrer" href="'+html.escape(self.url,quote=True)+'"><b>▶ OTWÓRZ PRYWATNE PETCREATOR STUDIO</b></a></p>'))
        print("Strona dostępna wyłącznie w uprawnionej sesji Colab. Jeśli prywatny proxy nie działa, użyj notebooka. Aby zakończyć po ukończeniu pracy: pet_studio.stop().")

def start_private_studio(backend,profile,gpu,*,confirmed=False,allow_remote=False,output_root="/content/petcreator-output"):
    check_eligible(confirmed)
    # This is the official notebook kernel proxy used by Colab's output utilities.
    from google.colab import output
    import gradio as gr
    import uvicorn
    from fastapi import FastAPI
    from app import build_app
    root=Path(output_root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    listener=bind_loopback()
    server=None
    thread=None
    try:
        port=listener.getsockname()[1]
        url=get_proxy_url(output.eval_js,port)
        demo=build_app(backend,allow_remote,profile,gpu,output_root=root)
        demo.queue(default_concurrency_limit=1,max_size=6)
        mounted=gr.mount_gradio_app(FastAPI(docs_url=None,redoc_url=None,openapi_url=None),demo,path="/",
                                  server_name="127.0.0.1",server_port=port,
                                  root_path=url.rstrip("/"),allowed_paths=[str(root)],
                                  max_file_size="32mb",ssr_mode=False,mcp_server=False)
        server=uvicorn.Server(uvicorn.Config(mounted,host="127.0.0.1",port=port,
                                            log_level="warning",access_log=False))
        thread=threading.Thread(target=server.run,kwargs={"sockets":[listener]},daemon=True)
        thread.start()
        deadline=time.monotonic()+30
        while not server.started and thread.is_alive() and time.monotonic()<deadline:
            time.sleep(.15)
        if not server.started:
            raise RuntimeError("PetCreator UI did not start")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/config",timeout=8) as response:
            if response.status!=200 or not isinstance(json.load(response).get("components"),list):
                raise RuntimeError("PetCreator UI config probe failed")
        print("PetCreator private Studio: local HTTP/config probe PASS. Browser connection and GPU generation are not yet verified.")
        return Studio(server,thread,listener,url)
    except BaseException:
        if server is not None:
            server.should_exit=True
        if thread is not None:
            thread.join(timeout=10)
        listener.close()
        raise
