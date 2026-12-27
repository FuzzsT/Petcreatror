import json
from pathlib import Path
import tempfile
import unittest
import sys
try:
    from PIL import Image
except ImportError:
    Image=None
from avatar_pipeline import checked_upload,normalize,logged,target_report

class Pipeline(unittest.TestCase):
    @unittest.skipIf(Image is None,'Pillow installed in Blender CI')
    def test_select_tiff_page(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"multi.tiff"
            Image.new("RGB",(320,320),"red").save(p,save_all=True,append_images=[Image.new("RGB",(320,320),"blue")])
            dest=normalize(p,Path(d)/"frame.png",tiff_page=1,calibrated=True)
            self.assertEqual(Image.open(dest).getpixel((0,0)),(0,0,255,255))
            with self.assertRaises(ValueError): normalize(p,dest,tiff_page=2)
    def test_upload_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(len(checked_upload({"a.jpg":b"a"},d)),1)
            for bundle in ({"../a.jpg":b"x"},{"a.exe":b"x"},{"a.glb":b"x","b.jpg":b"y"}):
                with self.assertRaises(ValueError): checked_upload(bundle,d)
            log=Path(d)/"worker.log"
            with self.assertRaisesRegex(RuntimeError,"TEST_ERROR"):
                logged([sys.executable,"-c","import sys; print('TEST_ERROR',file=sys.stderr);sys.exit(1)"],d,log)
            self.assertIn("TEST_ERROR",log.read_text())
    def test_notebook_and_targets(self):
        for name in ("PetCreator-Avatar-AIO.ipynb","PetCreator-DanceRig.ipynb"):
            nb=json.loads(Path(name).read_text())
            for cell in nb["cells"]:
                if cell["cell_type"]=="code": compile("".join(cell["source"]),name,"exec")
        for target in ("vrchat-prep","vtuber-prep"):
            self.assertIn("not a ready avatar",target_report(target)["readiness"])
if __name__=="__main__": unittest.main()
