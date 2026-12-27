from pathlib import Path
import tempfile
import unittest
import json
import struct
from triposr_worker import srgb_to_linear,matte_vertex_glb
from rig_validate import read_glb
try:
    import numpy as np
except ImportError:
    np=None

class ColorContract(unittest.TestCase):
    @unittest.skipIf(np is None,"numpy installed in Blender CI")
    def test_srgb_decode(self):
        actual=srgb_to_linear(np.array([0,.04045,.5,1.],dtype=np.float32))
        np.testing.assert_allclose(actual,[0,.0031308,.21404114,1],rtol=1e-5,atol=1e-7)
        with self.assertRaises(ValueError): srgb_to_linear(np.array([float("nan")]))
    def test_matte_json_retains_embedded_data(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"mesh.glb"
            doc={"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"COLOR_0":0,"POSITION":1}}]}]}
            e=json.dumps(doc).encode()
            e+=b" "*((-len(e))%4)
            binary=b"\x01\x02\x03\x04"
            other=struct.pack("<II",len(binary),0x004e4942)+binary
            f.write_bytes(struct.pack("<4sIIII",b"glTF",2,20+len(e)+len(other),len(e),0x4e4f534a)+e+other)
            matte_vertex_glb(f)
            out,blob=read_glb(f)
            self.assertEqual(blob,binary)
            p=out["meshes"][0]["primitives"][0]
            m=out["materials"][p["material"]]["pbrMetallicRoughness"]
            self.assertEqual(m["baseColorFactor"],[1,1,1,1])
            self.assertEqual(m["metallicFactor"],0)
if __name__=="__main__":unittest.main()
