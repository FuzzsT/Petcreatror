# TripoSR low-memory mode

The vendor documents around 6 GB VRAM for default TripoSR inference. The 24 GB recommendation applies to TRELLIS.2, not TripoSR. We do not change that requirement or pretend unsupported hardware has been validated.

- Auto chooses TripoSR on T4/L4 when the TRELLIS.2 requirements are not met. On 6–<10 GiB free, the default is quality 256 (128³ grid, preview); on a T4 with 14 GiB free, quality 512 (256³).
- TripoSR now queries flattened XYZ grids in bounded CUDA blocks, stores only density on CPU, extracts the surface with CPU marching cubes, then queries vertex colors in CUDA chunks. It processes each reference separately; no GPU tensor of the **entire** grid, density and all decoder features is retained.
- Explicit quality 1024 (384³) and 1536 (512³) are still possible on sufficient VRAM, though they may be slower and have significant CPU memory use. Smaller devices cap the grid based on measured free memory, and the actual grid is printed. No benchmark or guarantee of GPU inference from CPU tests.
- Worker messages and a quiet heartbeat are printed during model load, each reference, density, marching cubes and color stages. Full log: `generation.log` in the output run folder. All completed GLBs remain in that folder even if a later reference fails. No automatic retry/resubmission.

The 3D GLB contains geometry and vertex colors; no skeletal rig is generated. The reference images are not uploaded to a remote service by local TripoSR.

## Upright GLB export

The pinned [TripoSR viewer utility](https://github.com/VAST-AI-Research/TripoSR/blob/107cefdc244c39106fa830359024f6a2f1c78871/tsr/utils.py) converts its Z-up model to the GLB viewer orientation by two rotations: -90° about X, then +90° about Y. Previously PetCreator exported raw coordinates, making a recognizable fox appear sideways. New exports apply the same rigid transformation exactly once. No scaling, mirrored geometry or remeshing. Old ZIPs can use the legacy TripoSR orientation preset in Amberwing or equivalent rotations in Blender/viewer; do not apply twice. This corrects the axes, not rough or incomplete reconstruction or missing skeleton.
