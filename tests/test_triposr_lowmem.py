import unittest
from pathlib import Path
import tempfile
import sys
from accelerator import select_profile
from core import triposr_budget, validate_options, run_generation_logged
from triposr_worker import grid_ranges, grid_positions, mesh_from_density, orient_triposr_glb, TRIPOSR_GLTF_TRANSFORM

class MemoryContract(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(triposr_budget("256",6.2),(128,32768))
        self.assertEqual(triposr_budget("1536",7),(192,32768))
        self.assertEqual(triposr_budget("1536",10),(256,65536))
        self.assertEqual(triposr_budget("1536",14.42),(512,131072))
        self.assertEqual(triposr_budget("512",14.42),(256,131072))
        with self.assertRaises(RuntimeError): triposr_budget("512",5.9)
        self.assertEqual(select_profile("auto",True,8,7,7)["resolution"],"256")
        self.assertEqual(select_profile("auto",True,15,14.42,7)["resolution"],"512")
        validate_options("256",150000,1024,12,42,backend="triposr")
        with self.assertRaises(ValueError): validate_options("256",150000,1024,12,42,backend="trellis-local")
    def test_grid_bounds(self):
        self.assertEqual(list(grid_ranges(3,8)),[(0,8),(8,16),(16,24),(24,27)])
        with self.assertRaises(ValueError): grid_ranges(1,8)
    def test_export_orientation_called(self):
        class Mesh:
            def apply_transform(self,matrix): self.matrix=matrix
        mesh=Mesh()
        self.assertIs(orient_triposr_glb(mesh),mesh)
        self.assertEqual(mesh.matrix,TRIPOSR_GLTF_TRANSFORM)
    def test_worker_progress_and_error(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"generation.log"
            run_generation_logged([sys.executable,"-c","print('synthetic progress')"],td,p)
            self.assertIn("synthetic progress",p.read_text())
            with self.assertRaisesRegex(RuntimeError,"exit 7"):
                run_generation_logged([sys.executable,"-c","import sys; print('synthetic error'); sys.exit(7)"],td,p)
            self.assertIn("synthetic error",p.read_text())

try:
    import numpy as np
    import skimage
    NUMERIC=True
except ImportError:
    NUMERIC=False

@unittest.skipUnless(NUMERIC,"Dedicated numerical CI installs numpy and skimage")
class NumericalGeometry(unittest.TestCase):
    def test_chunk_grid_equals_full_xyz(self):
        axis=np.linspace(-0.9,0.9,7,dtype=np.float32)
        expected=np.stack(np.meshgrid(axis,axis,axis,indexing="ij"),axis=-1).reshape(-1,3)
        got=np.concatenate([grid_positions(a,b,7,0.9) for a,b in grid_ranges(7,31)])
        np.testing.assert_allclose(got,expected,rtol=0,atol=2e-7)
    def test_gltf_axes_no_distortion(self):
        r=np.array(TRIPOSR_GLTF_TRANSFORM,dtype=float)[:3,:3]
        np.testing.assert_array_equal(r @ np.array([0,0,1]), [0,1,0])
        np.testing.assert_array_equal(r @ np.array([1,0,0]), [0,0,-1])
        np.testing.assert_array_equal(r.T @ r,np.eye(3))
        self.assertAlmostEqual(np.linalg.det(r),1.0)
    def test_asymmetric_volume_coordinate_order(self):
        n=10;radius=1.0
        grid=np.zeros((n,n,n),np.float32)
        grid[1:4,3:8,5:7]=50
        vertices,faces=mesh_from_density(grid.reshape(-1),n,radius)
        expected=np.array([[0.5,2.5,4.5],[3.5,7.5,6.5]])/(n-1)*2-1
        np.testing.assert_allclose(np.stack((vertices.min(0),vertices.max(0))),expected,atol=1e-6)
        self.assertGreater(len(faces),0)
        self.assertGreaterEqual(faces.min(),0)
        self.assertLess(faces.max(),len(vertices))
        with self.assertRaises(RuntimeError):mesh_from_density(np.zeros(n**3),n,radius)
if __name__=="__main__": unittest.main()
