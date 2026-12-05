import sys, os, numpy as np, pyvista as pv
pv.OFF_SCREEN = True
CASE = sys.argv[1]; OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
RHO, U0, A, = 1.225, 15.0, 0.00506525
open(os.path.join(CASE, "case.foam"), "a").close()
r = pv.POpenFOAMReader(os.path.join(CASE, "case.foam"))
r.set_active_time_value(r.time_values[-1]); print("time", r.time_values[-1])
r.enable_all_patch_arrays() if hasattr(r,"enable_all_patch_arrays") else None
r.cell_to_point_creation = True
mb = r.read()
internal = mb["internalMesh"]; drone = mb["boundary"]["drone"]
print(internal.n_cells, drone.n_cells, list(drone.cell_data.keys()))
# --- drag from surface fields (kinematic p -> Pa) ---
dr = drone.extract_surface().compute_normals(cell_normals=True, point_normals=False, auto_orient_normals=False, consistent_normals=False, split_vertices=False)
areas = dr.compute_cell_sizes(length=False, volume=False)["Area"]
n = dr.cell_data["Normals"]
p = drone.cell_data["p"] * RHO
cen = dr.cell_centers().points; c0 = np.array([-0.046, 0.005, 0.02])
# OpenFOAM boundary normals point out of the fluid (into the body): F_pressure = sum(p * n * A)
print("normals pointing into body fraction:", (np.einsum("ij,ij->i", n, cen - c0) < 0).mean())
Fp = (p[:, None] * n * areas[:, None]).sum(0)
Fv = np.zeros(3)
if "wallShearStress" in drone.cell_data:
    Fv = -(drone.cell_data["wallShearStress"] * RHO * areas[:, None]).sum(0)
F = Fp + Fv
q = 0.5 * RHO * U0**2
res = dict(Fp=Fp, Fv=Fv, F=F, Cd=F[0]/(q*A), Cl=F[1]/(q*A), q=q)
print(res)
np.save(os.path.join(OUT, "_forces.npy"), np.r_[Fp, Fv])
# --- images ---
internal.point_data["U_mag"] = np.linalg.norm(internal.point_data["U"], axis=1)
drone.point_data["p_Pa"] = drone.point_data["p"] * RHO
ctr = (-0.046, 0.005, 0.02)
def shot(name, add, cam, title):
    pl = pv.Plotter(off_screen=True, window_size=(1600, 1000)); pl.set_background("white")
    add(pl); pl.camera_position = cam
    pl.add_text(title, font_size=12, color="black", position="upper_left")
    pl.add_text(f"OpenFOAM simpleFoam k-omega SST | air 15 m/s along +X | {internal.n_cells/1e6:.2f} M cells", font_size=9, color="gray", position="lower_left")
    pl.screenshot(os.path.join(OUT, name)); pl.close(); print("saved", name)
iso = [(-0.38, 0.20, 0.34), ctr, (0, 1, 0)]
sb = dict(color="black", title_font_size=18, label_font_size=14, n_labels=6, fmt="%.0f", vertical=True, position_x=0.88, position_y=0.2, height=0.6)
shot("01_surface_pressure_iso.png", lambda pl: pl.add_mesh(drone, scalars="p_Pa", cmap="jet", scalar_bar_args={**sb, "title": "Pressure [Pa]"}), iso, "Surface pressure on the drone, seen from the front-left (air comes from this side)")
front = [(-0.6, 0.005, 0.02), ctr, (0, 1, 0)]
shot("02_surface_pressure_front.png", lambda pl: pl.add_mesh(drone, scalars="p_Pa", cmap="jet", scalar_bar_args={**sb, "title": "Pressure [Pa]"}), front, "Surface pressure, view from upstream (flow comes toward you)")
sl = internal.slice(normal="z", origin=ctr).clip_box([-0.35, 0.6, -0.15, 0.17, -1, 1], invert=False)
def side(pl, sc, cm, title, clim=None):
    pl.add_mesh(sl, scalars=sc, cmap=cm, clim=clim, scalar_bar_args={**sb, "title": title, "fmt": "%.1f"})
    pl.add_mesh(drone, color="lightgray")
side_cam = [(0.12, 0.005, 1.1), (0.12, 0.005, 0.02), (0, 1, 0)]
shot("03_velocity_side_slice.png", lambda pl: side(pl, "U_mag", "jet", "Velocity [m/s]", (0, 20)), side_cam, "Velocity magnitude, vertical mid-plane (side view)")
sl.point_data["p_Pa"] = sl.point_data["p"] * RHO
shot("04_pressure_side_slice.png", lambda pl: side(pl, "p_Pa", "coolwarm", "Pressure [Pa]", (-150, 150)), side_cam, "Static pressure, vertical mid-plane (side view)")
slh = internal.slice(normal="y", origin=(0, 0.0135, 0)).clip_box([-0.35, 0.6, -1, 1, -0.25, 0.31], invert=False)
top_cam = [(0.12, 1.2, 0.02), (0.12, 0.0135, 0.02), (0, 0, -1)]
shot("05_velocity_top_slice.png", lambda pl: (pl.add_mesh(slh, scalars="U_mag", cmap="jet", clim=(0, 20), scalar_bar_args={**sb, "title": "Velocity [m/s]", "fmt": "%.1f"}), pl.add_mesh(drone, color="lightgray")), top_cam, "Velocity magnitude, horizontal plane through the arms (top view)")
seeds = np.vstack([pv.Line((-0.22, y, -0.11), (-0.22, y, 0.15), resolution=28).points for y in (0.0135, -0.012)])
src = pv.PolyData(np.array(seeds))
stl = internal.streamlines_from_source(src, vectors="U", max_length=1.5, integration_direction="forward", initial_step_length=0.5, max_steps=4000).clip_box([-0.3, 0.55, -0.12, 0.15, -0.2, 0.25], invert=False)
def streams(pl):
    pl.add_mesh(stl.tube(radius=0.0010), scalars="U_mag", cmap="jet", clim=(0, 20), scalar_bar_args={**sb, "title": "Velocity [m/s]", "fmt": "%.1f"})
    pl.add_mesh(drone, scalars="p_Pa", cmap="coolwarm", clim=(-150,150), show_scalar_bar=False)
shot("06_streamlines_iso.png", streams, [(-0.25, 0.40, 0.62), (0.10, 0.0, 0.02), (0, 1, 0)], "Streamlines around the drone")
