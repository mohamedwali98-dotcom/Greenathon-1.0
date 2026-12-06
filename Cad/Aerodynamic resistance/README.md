# Aerodynamic resistance: CFD on the drone (OpenFOAM)

SOLIDWORKS Flow Simulation isn't installed on this PC, so the drag study was run with
**OpenFOAM v1912** (open-source CFD, installed in WSL Ubuntu-24.04), on the same geometry as
`../3D modeling/Assem2.SLDASM`. These are real simulation results, not SOLIDWORKS screenshots.

## Setup
| Item | Value |
|---|---|
| Geometry | Assem2 (body, skids, camera, 4 motors, 4 propellers), rebuilt from the part STLs and placed with the assembly transforms (matches the SOLIDWORKS bounding box within 0.5 mm) |
| Flow | Air, 15 m/s, head-on along +X (forward flight, drone level, propellers **not** turning) |
| Air | ρ = 1.225 kg/m³, ν = 1.5e-5 m²/s, turbulence intensity 1 % |
| Solver | simpleFoam (steady, incompressible), k-ω SST turbulence model, wall functions |
| Domain | Box 2.8 × 1.2 × 1.2 m (drone ≈ 0.24 m): inlet 0.75 m upstream, outlet 2 m downstream, slip side walls |
| Mesh | snappyHexMesh, 827 k cells; surface cells ≈ 2.5 mm, edges ≈ 1.25 mm, refined wake box; checkMesh: max non-orthogonality 56°, 1 skewed face (acceptable) |
| Run | 800 iterations on 12 cores; pressure drag identical at iterations 700 and 800 (0.5276 N), so the result is converged |

## Results (15 m/s)
| Quantity | Value |
|---|---|
| Frontal area A | 50.7 cm² |
| Dynamic pressure q = ½ρU² | 137.8 Pa |
| **Pressure (form) drag** | **0.528 N** |
| Friction drag (flat-plate estimate*) | ≈ 0.01–0.03 N |
| **Total drag** | **≈ 0.54–0.56 N** |
| **Drag coefficient Cd** (based on A) | **≈ 0.76** (pressure only), ≈ 0.77–0.80 total |
| Lift (upward, from body shape) | 0.16 N (CL ≈ 0.23) |
| Power to overcome drag, P = D·V | ≈ 8 W |

\* The wall-shear-stress tool crashes in this OpenFOAM package, so friction was estimated as
q · Cf · S_wet with S_wet = 0.0328 m² and Cf between 0.0027 (laminar) and 0.0062 (turbulent),
at Re = 2.4e5. For a blunt shape like this drone, friction is only about 5 % of the drag.

Reading the images: the front faces of the body and motor pods are red (stagnation, about +136 Pa).
Low pressure forms on the top edges and behind the arms, and a slow wake (blue/green, under
8 m/s) trails behind the body and the skids. The body and the pods cause most of the drag.
Streamlining the front of the body or adding a fairing on the camera/skids would lower Cd.

## Limits
- Spinning propellers and their downwash are not modelled (no rotation or MRF), and the drone is level (no pitch angle).
- Steady RANS: the wake is time-averaged, so vortex shedding is not resolved.
- No boundary-layer cells (wall functions only), so friction drag is estimated, not computed.

## Screenshots
1. `01_surface_pressure_iso.png` surface pressure, seen from the front-left
2. `02_surface_pressure_front.png` surface pressure, view from upstream
3. `03_velocity_side_slice.png` velocity magnitude, vertical mid-plane (side view)
4. `04_pressure_side_slice.png` static pressure, vertical mid-plane
5. `05_velocity_top_slice.png` velocity magnitude, horizontal plane through the arms (top view)
6. `06_streamlines_iso.png` streamlines (coloured by speed) around the drone

## Reproduce
`cfd_scripts/`:
- `build_stl.py` merges the part STLs into `drone.stl`. It needs `comps.json` (component transforms), which was exported from SOLIDWORKS through its API.
- `gen_case.py` writes the OpenFOAM case. Then run `./Allrun` in WSL.
- `render.py` integrates the drag and renders the images (Python + pyvista).
