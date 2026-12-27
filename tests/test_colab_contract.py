import json
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

class ColabContract(unittest.TestCase):
    def test_readme_launch_links(self):
        text=(ROOT/"README.md").read_text()
        self.assertIn("colab-badge.svg",text)
        for name in ("PetCreator-OneClick.ipynb","PetCreator-Colab.ipynb"):
            self.assertIn("https://colab.research.google.com/github/FuzzsT/Petcreatror/blob/main/"+name,text)
    def test_notebooks(self):
        for name in ("PetCreator-OneClick.ipynb","PetCreator-Colab.ipynb"):
            nb=json.loads((ROOT/name).read_text())
            self.assertEqual(nb["metadata"]["accelerator"],"GPU")
            self.assertTrue(nb["metadata"]["colab"]["include_colab_link"])
            self.assertEqual(nb["metadata"]["gpuType"],"T4")
            for c in nb["cells"]:
                if c["cell_type"]=="code":
                    compile("".join(c["source"]),name,"exec")
    def test_profiles(self):
        from accelerator import select_profile
        self.assertEqual(select_profile("auto",True,15,14,7)["backend"],"triposr")
        self.assertEqual(select_profile("auto",True,40,35,8)["backend"],"trellis-local")
        self.assertEqual(select_profile("auto",True,40,10,8)["backend"],"triposr")
        with self.assertRaises(RuntimeError): select_profile("auto",False,0,0,0)
        with self.assertRaises(RuntimeError): select_profile("trellis-local",True,15,14,7)
        with self.assertRaises(RuntimeError): select_profile("auto",True,15,2,7)
        with self.assertRaises(RuntimeError): select_profile("trellis-space",False,0,0,0)
    def test_isolated_extensions_workspace(self):
        from colab_setup import isolated_setup_source
        source='mkdir -p /tmp/extensions\ncd /tmp/extensions/foo\n'
        result=isolated_setup_source(source)
        self.assertNotIn("/tmp/extensions",result)
        self.assertIn('"$PET_EXTENSIONS_DIR"/foo',result)
        self.assertIn('"$PET_EXTENSIONS_DIR"',result)
        with self.assertRaises(ValueError): isolated_setup_source("echo unrelated")
    def test_standalone_glb_contract(self):
        from core import inspect_glb
        import struct, tempfile
        def file(data):
            raw=json.dumps(data).encode()
            raw+=b" "*(-len(raw)%4)
            return struct.pack("<4sIIII",b"glTF",2,20+len(raw),len(raw),0x4e4f534a)+raw
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"a.glb"
            doc={"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}
            p.write_bytes(file(doc))
            self.assertEqual(inspect_glb(p)["skin_count"],0)
            doc["images"]=[{"uri":"https://example.com/image.png"}]
            p.write_bytes(file(doc))
            with self.assertRaises(ValueError): inspect_glb(p)
    def test_triposr_uses_managed_python(self):
        from colab_setup import triposr_environment_command
        cmd=triposr_environment_command("/usr/bin/uv",Path("/tmp/pet-env"))
        self.assertEqual(cmd,["/usr/bin/uv","venv","--python","3.11","--managed-python","/tmp/pet-env"])
        self.assertNotIn("--system-site-packages",cmd)
    def test_triposr_dependency_marker(self):
        import tempfile
        from colab_setup import triposr_marker
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"requirements.txt"
            p.write_text("a==1\n")
            first=triposr_marker(p,"rev")
            p.write_text("a==2\n")
            self.assertNotEqual(first,triposr_marker(p,"rev"))
        req=(ROOT/"requirements-triposr.txt").read_text()
        self.assertIn("transformers==4.36.2",req)
        self.assertIn("tokenizers==0.15.2",req)
        self.assertIn("huggingface-hub==0.36.0",req)
    def test_triposr_worker_command(self):
        from core import triposr_command
        cmd=triposr_command("/tmp/env/bin/python",Path("/tmp/TripoSR"),[Path("/tmp/in.png")],Path("/tmp/out"),256)
        self.assertEqual(cmd[0],"/tmp/env/bin/python")
        self.assertTrue(cmd[1].endswith("triposr_worker.py"))
        self.assertEqual(cmd[cmd.index("--resolution")+1],"256")
        self.assertIn("/tmp/in.png",cmd)
if __name__=="__main__": unittest.main()
