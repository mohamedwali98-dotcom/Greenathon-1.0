"""Per-zone litter statistics and a deterministic cleaning-priority score (pure Python).

score(zone) = proximity * sum_c hazard_weight[c] * density[c] * area[c]
  density[c]  = items of class c per 100 m2 of zone
  area[c]     = summed mask area of class c, m2
  proximity   = 1 + exp(-dist_to_water_m / water_scale_m)   (1 if distance unknown)
Ranking: score descending, then zone id ascending.
"""
from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass, field

import yaml


@dataclass(frozen=True)
class ClassStats:
    count: int
    density: float  # items per 100 m2
    area_m2: float


@dataclass(frozen=True)
class ZoneStats:
    zone: str
    rank: int
    count: int
    by_class: dict
    area_m2: float
    zone_area_m2: float
    dist_to_water_m: float | None
    proximity: float
    score: float
    score_norm: float
    change: int | None  # count delta vs previous flight; None if there is no previous flight


@dataclass(frozen=True)
class Stats:
    current_flight: str
    previous_flight: str | None
    total_count: int
    total_area_m2: float
    class_totals: dict
    zones: list = field(default_factory=list)


def load_config(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _flights_in_order(dets) -> list[str]:
    first = {}
    for d in dets:
        first[d.flight_id] = min(first.get(d.flight_id, d.timestamp), d.timestamp)
    return sorted(first, key=lambda f: (first[f], f))


def compute(detections, config: dict, flight: str | None = None) -> Stats:
    dets = [d for d in detections if d.confidence >= config["min_confidence"]]
    if not dets:
        raise ValueError(f"no detections at or above min_confidence={config['min_confidence']}")
    order = _flights_in_order(dets)
    current = flight or order[-1]
    if current not in order:
        raise ValueError(f"flight {current!r} not in data ({order})")
    i = order.index(current)
    previous = order[i - 1] if i > 0 else None

    cur = [d for d in dets if d.flight_id == current]
    prev_counts = Counter(d.zone for d in dets if d.flight_id == previous)
    zones_cfg = config.get("zones") or {}
    weights = config["hazard_weights"]

    raw = []
    for zone in sorted({d.zone for d in cur} | set(prev_counts)):
        zd = [d for d in cur if d.zone == zone]
        zc = zones_cfg.get(zone, {})
        zone_area = float(zc.get("area_m2", config["default_zone_area_m2"]))
        dist = zc.get("dist_to_water_m")
        if dist is None:
            ds = [d.dist_to_water_m for d in zd if d.dist_to_water_m is not None]
            dist = statistics.median(ds) if ds else None
        prox = 1.0 if dist is None else 1 + math.exp(-float(dist) / config["water_scale_m"])
        by_class = {}
        for c in sorted({d.cls for d in zd}):
            cd = [d for d in zd if d.cls == c]
            by_class[c] = ClassStats(len(cd), len(cd) / zone_area * 100, sum(d.area_m2 for d in cd))
        score = prox * sum(weights.get(c, 0) * s.density * s.area_m2 for c, s in by_class.items())
        change = None if previous is None else len(zd) - prev_counts.get(zone, 0)
        raw.append((zone, len(zd), by_class, sum(d.area_m2 for d in zd), zone_area, dist, prox, score, change))

    raw.sort(key=lambda r: (-r[7], r[0]))
    top = raw[0][7] if raw and raw[0][7] > 0 else 1.0
    zones = [ZoneStats(z, rank, n, bc, a, za, dist, p, s, 100 * s / top, ch)
             for rank, (z, n, bc, a, za, dist, p, s, ch) in enumerate(raw, start=1)]
    return Stats(current, previous, len(cur), sum(d.area_m2 for d in cur),
                 dict(sorted(Counter(d.cls for d in cur).items())), zones)


def stats_numbers(stats: Stats) -> set[float]:
    """Every number the report may quote."""
    nums = {float(stats.total_count), stats.total_area_m2, float(len(stats.zones))}
    nums |= {float(v) for v in stats.class_totals.values()}
    for z in stats.zones:
        nums |= {float(z.rank), float(z.count), z.area_m2, z.zone_area_m2, z.proximity, z.score, z.score_norm}
        if z.dist_to_water_m is not None:
            nums.add(float(z.dist_to_water_m))
        if z.change is not None:
            nums |= {float(z.change), float(abs(z.change))}
        for s in z.by_class.values():
            nums |= {float(s.count), s.density, s.area_m2}
    return nums
