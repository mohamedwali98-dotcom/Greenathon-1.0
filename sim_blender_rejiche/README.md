# Rejiche Beach (Mahdia, Tunisia) — Physics-Based Thermal LWIR & Marine Litter Simulation (Blender 5.3+)

Standalone, pure-environment Blender 5.3+ simulation of **Plage de Rejiche, Mahdia, Tunisia** (`35.4670°N, 11.0490°E` — official study site of the `TUN-MED-MAR-UAV-LITTER` dataset) featuring a real **solar-radiative + LWIR (8–14 µm) material physics engine**, **all 29 real-world-scale trash models**, **natural thrown poses**, **variable-density coastal hotspots**, and an **interactive 3D Viewport N-panel controller**.

> **Environment-only:** No drone rig or flight path is included — only static inspection cameras (`Cam_Overview_Rejiche`, `Cam_TopDown_Wide`, `Cam_TopDown_Hotspot`, `Cam_Trash_Closeup`).

---

## Project Files

- `rejiche_beach_sim.blend` — Ready-to-open Blender 5.3+ scene with all 4 View Layers, 29 hidden real-scale trash prototypes, 150 variable-density litter instances, and the embedded `rejiche_controls_panel.py` UI script.
- `build_rejiche_world.py` — Full procedural scene generator (terrain, Mediterranean sea, *Posidonia oceanica* ribbons, limestone outcrops, coastal dunes/palms/Mahdia villas, solar-thermal node groups, 29 trash prototypes, hotspot spawner).
- `rejiche_controls_panel.py` — Interactive `Rejiche Sim` 3D Viewport N-panel script (also embedded inside `rejiche_beach_sim.blend`).
- `render_previews.py` — Batch Cycles OptiX GPU preview renderer.
- `rejiche_metadata.json` — Complete ground-truth metadata (coordinates, thermal physics parameters, per-class counts, and every object's class, sub-class, dimensions, and world position).
- `previews/` — 11 visually verified Cycles OptiX renders (`01`–`11`).

---

## Real Material Solar-Radiative + LWIR Thermal Physics

Every material in the scene is driven by two shared shader node groups:

1. **`Thermal_Environment_Params`** — Live global environment parameters (`Sun_Irradiance_Wm2`, `Ambient_Air_C`, `Sky_Temp_C`, `Wind_Cooling`, and 3D `Sun_Dir`). Updating any value instantaneously recomputes every surface's physical temperature across the entire beach.
2. **`Thermal_IR_Radiometry`** — Computes per-pixel physical surface temperature and apparent LWIR (8–14 µm) radiometric temperature:
   - **Solar Energy Balance:**
     $$T_{\text{surf}} = T_{\text{air}} + \Delta T_{\text{evap}} + \alpha_s \cdot R_{\text{th}} \cdot I_{\text{norm}} \cdot (0.22 + 0.88\max(\mathbf{N}\cdot\mathbf{L}_{\text{sun}}, 0)) \cdot (1 - 0.35 W) - 4.2(1 - \text{AO}) + \delta_{\text{noise}}$$
   - **LWIR Radiometry & Grazing-Angle Sky Reflection:**
     $$\varepsilon_{\text{eff}} = \max\!\left(0.04,\; \varepsilon\cdot(1 - 0.24\,\text{Facing}^3)\right), \qquad T_{\text{app}} = \varepsilon_{\text{eff}}\,T_{\text{surf}} + (1 - \varepsilon_{\text{eff}})\,T_{\text{sky}}$$
   - Mapped onto the **YOSEEN Infrared Ironbow** palette (deep electric royal blue → indigo → violet → magenta → crimson → fiery orange → golden yellow → luminous yellow-white).

| Material Family | Solar Absorptance ($\alpha_s$) | Thermal Impedance ($R_{\text{th}}$) | LWIR Emissivity ($\varepsilon$) | Midday LWIR Signature (YOSEEN Ironbow) |
| :--- | :---: | :---: | :---: | :--- |
| **Bare Aluminum Can / Metal Foil** | `0.20` | `18` | `0.14–0.30` | Stark **deepest royal blue** (reflects 4 °C clear sky) |
| **Mediterranean Sea** | `0.90` | `2.8` (`-8.5 °C` buffer) | `0.96` | **Deep electric royal blue** |
| **Wet Swash Sand / Wet *Posidonia*** | `0.65–0.74` | `7–11` (`-5 °C` evap.) | `0.95` | **Indigo → violet** shoreline gradient |
| **Glass Bottles & Shards** | `0.14–0.26` | `14–16` | `0.92` | **Cool violet-indigo** (transmits sunlight; metallic neck foil drops to royal blue) |
| **Cardboard, Wood, White Fabric/Cup** | `0.28–0.54` | `18–22` | `0.89–0.92` | **Purple-magenta** (shaded cavities cooler) |
| **Dry Rejiche Sand** | `0.50` | `26.5` | `0.91` | **Magenta troughs / crimson-red sunlit wind ripples** |
| **PET Bottles, Crates, Ropes, Coral Towel** | `0.64–0.76` | `30–36` | `0.91–0.93` | **Bright fiery orange** (white towel stripes stay cool violet!) |
| **Dark Navy Fabric / Rubber Flip-Flop** | `0.86–0.88` | `34–35` | `0.93` | **Glowing golden yellow** |
| **Black LDPE Plastic Bag** | `0.95` | `40` | `0.93` | **Blazing luminous yellow-white** |

---

## Using the Interactive Controls Inside Blender

1. Open `rejiche_beach_sim.blend` in **Blender 5.3+**.
2. Open the embedded `rejiche_controls_panel.py` in the **Scripting / Text Editor** workspace and click **Run Script** (or enable Python auto-execution so it loads automatically).
3. In the 3D Viewport, press **`N`** and click the **`Rejiche Sim`** tab:
   - **Sensor Mode:** 1-click switch between `RGB`, `Ironbow IR`, `White-Hot`, and `TUN-MED Mask` (updates both Viewport and F12 render).
   - **Solar & Thermal Physics (Live):** Drag `Sun Irradiance (W/m²)`, `Sun Elevation/Azimuth`, `Air Temp`, `Sky LWIR Temp`, `Wind Cooling`, or click `Noon` / `Morn` / `Cloud` / `Night` presets to watch every material react physically in real time.
   - **Beach Selection Area:** Adjust `X Min/Max` and `Inland Min/Max` (with an optional viewport-only wireframe area guide).
   - **Spatial Density & Per-Class Counts:** Switch between `Natural Hotspots` (variable density), `Shoreline Wrack`, and `Uniform Grid`, tune hotspot count, clustering, buried ratio, and individual counts for all 7 `TUN-MED-MAR-UAV-LITTER` classes (`Cardboard`, `Fabrics`, `Glass`, `Metal`, `Other`, `Plastic`, `Wood`), then click **Regenerate Trash Distribution**.

---

## View Layers & Linear AOVs

| View Layer | Output | Recommended Color Management |
| :--- | :--- | :--- |
| `01_RGB_Environment` | Photorealistic Rejiche daylight PBR | `AgX`, Denoising ON |
| `02_Thermal_IR_WhiteHot` | Calibrated LWIR grayscale (`14 °C → 58 °C`) | `Standard`, Denoising OFF |
| `03_Thermal_IR_Ironbow` | YOSEEN Ironbow false-color LWIR | `Standard`, Denoising OFF |
| `04_Semantic_Mask_TUNMED` | Pixel-exact 7-class `TUN-MED-MAR-UAV-LITTER` mask | `Standard`, Denoising OFF |

Every View Layer also outputs simultaneous linear AOVs: `Thermal_Temp_Norm`, `Thermal_Ironbow`, `Emissivity`, and `Semantic_Mask`.
