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
if __name__=="__main__": unittest.main()
