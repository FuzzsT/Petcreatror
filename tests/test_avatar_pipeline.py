import json
from pathlib import Path
import tempfile
import unittest
import sys
try:
    from PIL import Image
except ImportError:
    Image=None
from avatar_pipeline import checked_upload,normalize,logged,target_report,choose_reference,reference_name_score,image_quality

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
    def test_reference_auto_selection(self):
        names=["01-neutral-standing.png","02-sitting.png","03-wave.png","04-walk.png",
               "05-flight-wings-up.png","06-flight-wings-open.png","07-stretch.png"]
        paths=list(map(Path,names))
        for order in (paths,list(reversed(paths))):
            self.assertEqual(choose_reference(order)[0].name,names[0])
        self.assertIsNone(choose_reference(paths[1:])[0])
        self.assertIsNone(choose_reference(paths[1:],"auto-best")[0])
        self.assertIsNone(choose_reference([Path("unknown.png")])[0])
        self.assertEqual(choose_reference([Path("unknown.png")],"auto-best")[0].name,"unknown.png")
        self.assertIsNone(choose_reference(paths,qualities={names[0]:-1})[0])
        self.assertLess(reference_name_score("neutral-standing-wave.png"),0)
        self.assertEqual(choose_reference([Path("A-pose.png")])[0].name,"A-pose.png")
        alternatives=list(map(Path,["neutral-standing-a.png","neutral-standing-b.png"]))
        self.assertEqual(choose_reference(alternatives,qualities={alternatives[0].name:.5,alternatives[1].name:1.0})[0],alternatives[1])
    @unittest.skipIf(Image is None,'Pillow installed in Blender CI')
    def test_foreground_quality(self):
        with tempfile.TemporaryDirectory() as d:
            blank=Path(d)/"blank.png"
            good=Path(d)/"good.png"
            Image.new("RGBA",(320,320),(0,0,0,0)).save(blank)
            im=Image.new("RGBA",(320,320),(0,0,0,0))
            im.paste((200,80,40,255),(90,30,230,290));im.save(good)
            self.assertEqual(image_quality(blank),-1)
            self.assertGreater(image_quality(good),0)
    def test_notebook_and_targets(self):
        for name in ("PetCreator-Avatar-AIO.ipynb","PetCreator-DanceRig.ipynb"):
            nb=json.loads(Path(name).read_text())
            for cell in nb["cells"]:
                if cell["cell_type"]=="code": compile("".join(cell["source"]),name,"exec")
        for target in ("vrchat-prep","vtuber-prep"):
            self.assertIn("not a ready avatar",target_report(target)["readiness"])
if __name__=="__main__": unittest.main()
