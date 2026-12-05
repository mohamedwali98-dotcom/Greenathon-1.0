# Shock test: hard landing after a 2 m fall (SOLIDWORKS Simulation)

Study `HardLanding_2m_CFRP` is saved in `../3D modeling/Assem2.SLDASM` (Simulation tab).

## Why a static study and not a Drop Test
SOLIDWORKS Drop Test needs a **Simulation Professional** license. On this license it stops with
"authorization failed". The study `DropTest_2m_CFRP` (2 m from the lowest point, gravity normal
to Top Plane) is still set up in the assembly, so it can be run on a machine with that license.
For now the impact is replaced by an **equivalent static load**.

## Setup
| Item | Value |
|---|---|
| Material (all parts) | CFRP, treated as quasi-isotropic: E = 70 GPa, ν = 0.1, G = 5 GPa, ρ = 1600 kg/m³, tensile/yield 600 MPa, compressive 570 MPa |
| Fixture | Fixed geometry on the 4 skid feet (the faces touching the ground) |
| Load | Body acceleration normal to Top Plane, pointing down: **1962 m/s² (≈ 200 g)** |
| Load derivation | Fall from h = 2 m → v = √(2gh) ≈ 6.26 m/s; stopped over d = 10 mm (assumed) → a = v²/(2d) ≈ 1962 m/s² |
| Mesh | Solid, high quality, default size (≈ 4.9 mm) → 73 k nodes, 38 k elements |

## Results
| Result | Value |
|---|---|
| Max von Mises stress | **107.5 MPa** |
| Min factor of safety (max von Mises) | **5.6** |
| Max resultant displacement | 1.6 mm (propeller tips) |
| Max vertical sag (UY) | −1.56 mm |

The CFRP structure holds the 200 g landing with a safety factor of 5.6. The propeller blades bend
the most. The stopping distance (10 mm) is an assumption: a harder ground (5 mm) doubles the load
and halves the safety factor (≈ 2.8). Isotropic CFRP is a simplification; a real laminate is
weaker across the fibres.

## Screenshots
1. `01_von_mises_stress_iso.png` von Mises stress, isometric view
2. `02_von_mises_stress_front.png` von Mises stress, front view (load arrow pointing down)
3. `03_displacement_iso.png` resultant displacement, isometric view
4. `04_displacement_front.png` resultant displacement, front view
5. `05_equivalent_strain_iso.png` equivalent strain
6. `06_factor_of_safety_iso.png` factor of safety (legend capped at 10)
7. `07_factor_of_safety_bottom.png` factor of safety, bottom view
