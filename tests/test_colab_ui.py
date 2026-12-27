import importlib.util
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import types
import sys
import urllib.request

from colab_ui import bind_loopback, check_eligible, validate_proxy_url, quality_choices, check_quality, get_proxy_url

class StudioContract(unittest.TestCase):
    def test_notebook_is_explicit_opt_in(self):
        nb=json.loads((Path(__file__).resolve().parents[1]/"PetCreator-Studio.ipynb").read_text())
        self.assertEqual(nb["metadata"]["accelerator"],"GPU")
        code=["".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"]
        for c in code:
            compile(c,"studio.ipynb","exec")
        self.assertIn("CONFIRM_ELIGIBLE_COLAB = False",code[0])
        self.assertLess(code[0].index("if not CONFIRM_ELIGIBLE_COLAB"),code[0].index("prepare(BACKEND"))
        tree=ast.parse(code[0])
        start=next(n for n in tree.body if isinstance(n,ast.If) and isinstance(n.test,ast.UnaryOp))
        self.assertFalse(any(isinstance(n,ast.Raise) for n in ast.walk(start)))
        self.assertIn("uploaded=files.upload()",code[0])
        self.assertIn("if CONFIRM_ELIGIBLE_COLAB:",code[0])
        with self.assertRaises(ValueError):
            check_eligible(False)
        check_eligible(True)

    def test_proxy_validation(self):
        for url in ("https://23765-gpu-t4-s-abc.us-central1.prod.r.colab.dev/",
                    "https://session-123.colab.googleusercontent.com/"):
            self.assertEqual(validate_proxy_url(url),url)
        for url in ("http://session.colab.dev/","https://session.colab.dev.evil.test/",
                    "https://evil@session.colab.dev/","https://session.colab.dev:9999/",
                    "https://session.colab.dev/?token=unknown","https://evil.test/",
                    "https://other.googleusercontent.com/"):
            with self.assertRaises(ValueError):
                validate_proxy_url(url)

    def test_proxy_retry(self):
        calls=[]
        def eval_js(code):
            calls.append(code)
            if len(calls)<3:
                raise RuntimeError("await connected: disconnected")
            return "https://synthetic.colab.dev/"
        self.assertEqual(get_proxy_url(eval_js,12345,sleep=lambda _:None),"https://synthetic.colab.dev/")
        self.assertEqual(len(calls),3)
        with self.assertRaises(ValueError):
            get_proxy_url(lambda _: "https://evil.test/",12345,sleep=lambda _:None)

    def test_loopback_and_gpu_quality(self):
        listener=bind_loopback()
        try:
            self.assertEqual(listener.getsockname()[0],"127.0.0.1")
            self.assertGreater(listener.getsockname()[1],0)
        finally:
            listener.close()
        self.assertNotIn("256",quality_choices("trellis-local"))
        check_quality("triposr","512")
        with self.assertRaises(ValueError):
            check_quality("trellis-local","256")

    @unittest.skipUnless(importlib.util.find_spec("gradio"),"Live UI smoke requires installed Gradio")
    def test_local_ui_and_cleanup(self):
        from colab_ui import start_private_studio
        proxy=types.SimpleNamespace(eval_js=lambda code:"https://synthetic.colab.dev/")
        colab=types.ModuleType("google.colab"); colab.output=proxy
        google=types.ModuleType("google");google.colab=colab
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,{"google":google,"google.colab":colab}):
            studio=start_private_studio("triposr",{"resolution":"512","texture":1024,"profile":"test"},{"name":"mock GPU"},confirmed=True,output_root=tmp)
            try:
                self.assertTrue(studio.is_running())
                port=studio.listener.getsockname()[1]
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/config",timeout=8) as response:
                    config=json.load(response)
                self.assertTrue(config["components"])
            finally:
                studio.stop()
            self.assertFalse(studio.is_running())

if __name__=="__main__":
    unittest.main()
