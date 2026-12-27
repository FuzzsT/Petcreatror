import json
from pathlib import Path
import unittest

from multiview_contract import camera_manifest, selected_indices, validate_names, validate_gpu, MODEL_SHA256

class MultiViewContract(unittest.TestCase):
    def test_exact_upstream_cameras(self):
        manifest=camera_manifest(6)
        self.assertEqual([(x["azimuth"],x["elevation"]) for x in manifest],
                         [(30,20),(90,-10),(150,20),(210,-10),(270,20),(330,-10)])
        self.assertEqual(selected_indices(4),(0,2,4,5))
        self.assertEqual([x["slot"] for x in camera_manifest(4)],[1,3,5,6])
        self.assertTrue(all(x["radius"]==4.0 and x["fov"]==30 for x in manifest))
        self.assertEqual(len(MODEL_SHA256),64)
    def test_order_mismatch_duplicate_and_arbitrary_pose_rejected(self):
        self.assertEqual(validate_names(["view06.png","view01.jpg","view05.webp","view03.png"],4),
                         ["view01.jpg","view03.png","view05.webp","view06.png"])
        for names,count in [(["pose1.png"]*4,4),
                            (["view01.png","view01.jpg","view05.png","view06.png"],4),
                            (["view01.png","view02.png","view03.png","view04.png"],4),
                            (["../view01.png","view03.png","view05.png","view06.png"],4)]:
            with self.assertRaises(ValueError):
                validate_names(names,count)
    def test_gpu_and_notebook_optin(self):
        validate_gpu(14.4,7)
        with self.assertRaises(RuntimeError): validate_gpu(7.5,7)
        with self.assertRaises(RuntimeError): validate_gpu(20,0)
        nb=json.loads((Path(__file__).resolve().parents[1]/"PetCreator-MultiView.ipynb").read_text())
        self.assertEqual(nb["metadata"]["accelerator"],"GPU")
        code="".join(next(c for c in nb["cells"] if c["cell_type"]=="code")["source"])
        compile(code,"multiview.ipynb","exec")
        self.assertIn("CONFIRM_CALIBRATED = False",code)
        self.assertLess(code.index("if not CONFIRM_CALIBRATED"),code.index("files.upload()"))

if __name__=="__main__":
    unittest.main()
