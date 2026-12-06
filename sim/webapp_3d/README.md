# Plage de La Marsa 3D — Google Maps Platform Photorealistic 3D + Real-Scale Litter

An interactive 3D web application built with the **Google Maps JavaScript API (`maps3d`)** and **Places API (New)** that streams the real-world 3D geometry of **Plage de La Marsa (Tunisia)** at true metric dimensions and places **29 diversified, exact real-world-dimension 3D trash models** (`.glb`, pure core glTF PBR) equally distributed along the beach.

## Quick Start

1. **Get a Google Maps API Key (free prototyping option available):**
   - **Prototyping (Zero-Cost):** Mint a free [Maps Demo Key](https://mapsplatform.google.com/maps-demo-key?utm_campaign=gmp_git_agentskills_v1).
   - **Production:** Create a restricted key in the [Google Cloud Console](https://console.cloud.google.com/google/maps-apis/credentials?utm_campaign=gmp_git_agentskills_v1) with **Maps JavaScript API** and **Places API (New)** enabled, restricted by **HTTP Referrer** and **API restrictions** ([guide](https://docs.cloud.google.com/api-keys/docs/add-restrictions-api-keys?utm_campaign=gmp_git_agentskills_v1)).
2. *(Optional)* Copy `.env.example` to `.env` and set `GOOGLE_MAPS_API_KEY=...` (or paste the key directly in the browser modal on startup).
3. Start the local server (required so `.glb` models load with valid CORS & `model/gltf-binary` headers):
   ```powershell
   python serve.py
   ```
4. Open **http://127.0.0.1:8080** in your browser.

## Features
- **Real-World 3D La Marsa Plage:** Resolves `"Plage de La Marsa, Tunisia"` live via `Place.searchByText()` (no hardcoded coordinates) and streams Google's Photorealistic 3D Map (`Map3DElement`) at true 1:1 scale.
- **29 Diversified Real-Scale `.glb` Trash Models** (`assets/glb/`, cataloged with exact measured cm dimensions in `assets/trash_catalog.json`):
  - **0 Cardboard (5):** open shipping box (`38×26 cm`), milk carton (`20×7 cm`), pizza box (`32×32 cm`), torn cardboard sheet (`42×28 cm`), cigarette pack (`8.8×5.5 cm`).
  - **1 Fabrics (3):** crumpled navy T-shirt (`48×36 cm`), coral beach towel (`68×46 cm`), white cloth scrap (`32×24 cm`).
  - **2 Glass (3):** 750 ml green bottle (`29.5×7.6 cm`), 330 ml amber bottle (`23×6.2 cm`), broken glass shards (`18×16 cm`).
  - **3 Metal (4):** 330 ml red aluminum can (`11.6×6.6 cm`), crushed blue aluminum can, tin food can (`11×7.6 cm`), rusted steel bracket scrap (`34×9 cm`).
  - **4 Other (3):** teal marine rope coil (`46×44 cm`), weathered hemp rope (`54×48 cm`), rubber flip-flop (`27×10.5 cm`).
  - **5 Plastic (8):** 1.5 L PET bottle (`31×8.8 cm`), crushed 0.5 L green bottle (`21×7 cm`), HDPE bottle cap (`3.1×3.1 cm`), black garbage bag (`52×40 cm`), blue grocery bag (`42×34 cm`), crinkled foil snack wrapper (`22×15 cm`), disposable cup (`11.5×8 cm`), blue plastic crate (`38×26 cm`).
  - **6 Wood (3):** slatted wooden fish crate (`50×32 cm`), broken timber planks (`62×16 cm`), drifted tree trunk section (`85×19 cm`).
- **Equal Distribution Along the Real Shoreline:** Places **84 objects (12 per each of the 7 TUN-MED global classes)** across a stratified 14 × 3 coastal strip clamped directly to the real 3D ground (`CLAMP_TO_GROUND`), with a 2-click **"Align Beach Strip"** tool to span any exact stretch of La Marsa's sand.
- **True 1× Scale + Visibility Boost (`1× / 3× / 6× / 10×`)**, **Interactive 3D Popovers** (exact dimensions, class/sub-class, GPS, LWIR apparent temp), and **RGB / Thermal Ironbow / Thermal White-Hot** viewport modes.

## Google Maps Platform Compliance & Terms Notes
- Use of Google Maps Platform is subject to the [Google Maps Platform Terms of Service](https://cloud.google.com/maps-platform/terms?utm_campaign=gmp_git_agentskills_v1), [Maps Service Specific Terms](https://cloud.google.com/maps-platform/terms/maps-service-terms?utm_campaign=gmp_git_agentskills_v1), and [Acceptable Use Policy](https://cloud.google.com/maps-platform/terms/aup?utm_campaign=gmp_git_agentskills_v1) (and [EEA Terms](https://cloud.google.com/terms/maps-platform/eea?utm_campaign=gmp_git_agentskills_v1) if billed in the EEA).
- **No ML/AI Training:** Do **not** use Google Maps 3D Tiles, imagery, or Places content to train, fine-tune, or improve ML/AI models. For synthetic ML training datasets, use the standalone procedural Blender world (`la_marsa_plage_sim.blend`).
- **No Scraping / Offline Export:** Live streaming via `Map3DElement` complies with anti-scraping and caching limits.
- **Billing & Launch Stage:** Prototyping is free with the Maps Demo Key; production usage incurs Google Cloud billing. The `maps3d` beta channel includes Pre-GA features without standard GA SLAs.
