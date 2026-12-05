import json, numpy as np, pyvista as pv
comps = json.load(open("comps.json"))
parts=[]
for d in comps:
    pn = d["path"].split("\\")[-1].replace(".SLDPRT",".STL")
    m = pv.read(rf"D:/Projects 2026/Greenathone 1.0/Cad/3D modeling/{pn}").triangulate()
    p = m.points/1000.0
    lo = np.array(d["bodybox"][:3]); size_sw = np.array(d["bodybox"][3:])-lo
    print(d["name"], "stl size", np.round(np.ptp(p,axis=0)*1000,2), "sw size", np.round(size_sw*1000,2))
    p = p - p.min(axis=0) + lo
    T = d["T"]; R = np.array(T[:9]).reshape(3,3); t = np.array(T[9:12]); s = T[12]
    m.points = (p @ R)*s + t
    parts.append(m)
drone = parts[0].merge(parts[1:])
print("assembly bounds", np.round(drone.bounds,4), drone.n_cells)
drone.save(r"C:/Users/moham/AppData/Local/Temp/claude/s/713086370891/scratchpad/drone.stl", binary=False)
