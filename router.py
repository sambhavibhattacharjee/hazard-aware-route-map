import hashlib
import math
import os
import pickle
import threading

import networkx as nx
import numpy as np
import osmnx as ox
from detector import detect_road_hazards

DEFAULT_PLACE = "Khardaha, West Bengal, India"
VALID_MODES = ("drive", "walk", "bike", "train")
VALID_TIMES = ("morning", "night")

# How strongly potholes matter for each mode (1.0 = full penalty).
# Bikes feel potholes the most; trains run on rails, so potholes don't affect them.
HAZARD_SENSITIVITY = {"drive": 1.0, "walk": 1.0, "bike": 1.3, "train": 0.0}

# Train mode: which OpenStreetMap tracks count, and how far you'd walk to reach them.
RAIL_FILTER = '["railway"~"^(rail|subway|light_rail)$"]["service"!~"yard|siding|spur|crossover"]'
RAIL_MAX_ACCESS_M = 2500        # no rail line within 2.5 km of start/destination = "no train here"
RAIL_SPEED_KMH = 35.0           # average incl. station stops (Kolkata suburban/metro)
RAIL_WAIT_MIN = {"morning": 8.0, "night": 15.0}
WALK_SPEED_KMH = 4.8

# One fixed region, downloaded ONCE per travel mode and kept in memory.
# Covers Khardaha, Sodepur, Birati, Dum Dum, Salt Lake, New Town and north/central Kolkata.
# Widen it if your users go further (a bigger box = longer first download).
REGION_BBOX = (88.30, 22.50, 88.56, 22.78)  # (west, south, east, north)

BASE_DIR = os.path.dirname(__file__)
CACHE_DIR = os.path.join(BASE_DIR, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

ox.settings.use_cache = True
ox.settings.cache_folder = CACHE_DIR
ox.settings.log_console = False

_HAZARD_CACHE: dict[tuple[str, float], dict] = {}
_GRAPHS: dict[str, "GraphBundle"] = {}
_GRAPH_LOCK = threading.Lock()
EARTH_R_M = 6_371_000.0


# ---------------------------------------------------------------- helpers

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * radius_km * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def _haversine_m_vec(lat_arr: np.ndarray, lon_arr: np.ndarray, lat: float, lon: float) -> np.ndarray:
    """Distance in metres from many points to one point, all at once (numpy)."""
    phi1 = np.radians(lat_arr)
    phi2 = math.radians(lat)
    dphi = phi2 - phi1
    dlam = math.radians(lon) - np.radians(lon_arr)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * math.cos(phi2) * np.sin(dlam / 2) ** 2
    return 2 * EARTH_R_M * np.arcsin(np.sqrt(a))


def _path_length_meters(G: nx.MultiDiGraph, nodes: list[int]) -> float:
    total = 0.0
    for u, v in zip(nodes[:-1], nodes[1:]):
        edge_bundle = G.get_edge_data(u, v)
        if edge_bundle:
            total += min(float(d.get("length", 0.0)) for d in edge_bundle.values())
    return total


def _default_speed_kmh(travel_mode: str, time_of_day: str) -> float:
    if travel_mode == "walk":
        return 4.8 if time_of_day == "morning" else 4.2
    if travel_mode == "bike":
        return 15.0 if time_of_day == "morning" else 12.0
    if travel_mode == "train":
        return RAIL_SPEED_KMH
    return 36.0 if time_of_day == "morning" else 28.0


def _path_coords(G: nx.MultiDiGraph, nodes: list[int]) -> list[list[float]]:
    """Lat/lon points along the path, following each road's or track's real curve
    (not just straight lines between junctions)."""
    coords: list[list[float]] = []
    for u, v in zip(nodes[:-1], nodes[1:]):
        bundle = G.get_edge_data(u, v) or {}
        if not bundle:
            continue
        d = min(bundle.values(), key=lambda a: float(a.get("length", 0.0)))
        geom = d.get("geometry")
        u_lat, u_lon = G.nodes[u]["y"], G.nodes[u]["x"]
        if geom is not None:
            pts = [(float(y), float(x)) for x, y in geom.coords]
            # make sure the curve runs from u to v
            if (pts[0][0] - u_lat) ** 2 + (pts[0][1] - u_lon) ** 2 > (pts[-1][0] - u_lat) ** 2 + (pts[-1][1] - u_lon) ** 2:
                pts.reverse()
        else:
            pts = [(float(u_lat), float(u_lon)), (float(G.nodes[v]["y"]), float(G.nodes[v]["x"]))]
        if coords:
            pts = pts[1:]
        coords.extend([[a, b] for a, b in pts])
    if not coords and nodes:
        coords = [[float(G.nodes[nodes[0]]["y"]), float(G.nodes[nodes[0]]["x"])]]
    return coords


def _cached_detect_road_hazards(image_path: str, confidence_threshold: float) -> dict:
    key = (os.path.abspath(image_path), round(float(confidence_threshold), 4))
    if key not in _HAZARD_CACHE:
        _HAZARD_CACHE[key] = detect_road_hazards(image_path, confidence_threshold=confidence_threshold)
    return _HAZARD_CACHE[key]


# ---------------------------------------------------------------- graph loading

class GraphBundle:
    """A graph plus numpy arrays for fast nearest-node and near-hazard lookups."""

    def __init__(self, G: nx.MultiDiGraph):
        self.G = G

        node_ids = list(G.nodes)
        self.node_ids = np.array(node_ids)
        self.node_lat = np.array([G.nodes[n]["y"] for n in node_ids], dtype=float)
        self.node_lon = np.array([G.nodes[n]["x"] for n in node_ids], dtype=float)
        pos = {n: i for i, n in enumerate(node_ids)}

        uv = list({(u, v) for u, v in G.edges()})
        self.edge_uv = uv
        iu = np.array([pos[u] for u, _ in uv])
        iv = np.array([pos[v] for _, v in uv])
        self.edge_mid_lat = (self.node_lat[iu] + self.node_lat[iv]) / 2.0
        self.edge_mid_lon = (self.node_lon[iu] + self.node_lon[iv]) / 2.0

    def contains(self, lat: float, lon: float) -> bool:
        return (self.node_lat.min() <= lat <= self.node_lat.max()
                and self.node_lon.min() <= lon <= self.node_lon.max())

    def nearest_node(self, lat: float, lon: float) -> int:
        # Equirectangular approximation: plenty accurate at city scale, and very fast.
        dx = (self.node_lon - lon) * math.cos(math.radians(lat))
        dy = self.node_lat - lat
        return int(self.node_ids[np.argmin(dx * dx + dy * dy)])

    def edges_near(self, lat: float, lon: float, radius_m: float) -> set[tuple[int, int]]:
        d = _haversine_m_vec(self.edge_mid_lat, self.edge_mid_lon, lat, lon)
        return {self.edge_uv[i] for i in np.nonzero(d <= radius_m)[0]}

    @property
    def component(self) -> np.ndarray:
        """Which connected piece of the network each node belongs to (computed once)."""
        if getattr(self, "_component", None) is None:
            comp_of = {}
            for i, nodes in enumerate(nx.weakly_connected_components(self.G)):
                for n in nodes:
                    comp_of[n] = i
            self._component = np.array([comp_of[n] for n in self.node_ids])
        return self._component

    def snap_pair_same_component(self, start, end, max_m: float):
        """Nearest track nodes to start and end that are on the SAME connected rail network.
        (In Kolkata, metro lines and suburban railway are not joined, so the closest track
        to each point may not connect.) Returns (start_node, end_node, start_dist_m, end_dist_m)."""
        ds = _haversine_m_vec(self.node_lat, self.node_lon, *start)
        de = _haversine_m_vec(self.node_lat, self.node_lon, *end)
        near_s, near_e = ds <= max_m, de <= max_m
        km = max_m / 1000.0
        if not near_s.any():
            raise ValueError(f"No railway or metro line within {km:g} km of the start point. Try Drive, Bike or Walk.")
        if not near_e.any():
            raise ValueError(f"No railway or metro line within {km:g} km of the destination. Try Drive, Bike or Walk.")

        comp = self.component
        shared = np.intersect1d(np.unique(comp[near_s]), np.unique(comp[near_e]))
        if shared.size == 0:
            raise ValueError("The rail lines near your start and destination aren't connected "
                             "(for example, a metro line and a suburban line). Try another mode.")

        best = None
        for c in shared:
            in_c = comp == c
            i_s = int(np.argmin(np.where(in_c, ds, np.inf)))
            i_e = int(np.argmin(np.where(in_c, de, np.inf)))
            score = ds[i_s] + de[i_e]
            if best is None or score < best[0]:
                best = (score, i_s, i_e)
        _, i_s, i_e = best
        return int(self.node_ids[i_s]), int(self.node_ids[i_e]), float(ds[i_s]), float(de[i_e])


def _make_bidirectional(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Rail tracks can be travelled both ways; add the reverse of any one-way edge."""
    for u, v, d in list(G.edges(data=True)):
        if not G.has_edge(v, u):
            G.add_edge(v, u, **d)
    return G


def _download_graph(west, south, east, north, travel_mode) -> nx.MultiDiGraph:
    if travel_mode == "train":
        # Keep every rail line (retain_all), not just the biggest connected one,
        # so separate metro lines are kept too.
        kwargs = dict(custom_filter=RAIL_FILTER, simplify=True, retain_all=True)
        try:  # osmnx >= 2.0
            G = ox.graph_from_bbox(bbox=(west, south, east, north), **kwargs)
        except TypeError:  # osmnx 1.x
            G = ox.graph_from_bbox(north, south, east, west, **kwargs)
        return _make_bidirectional(G)

    try:  # osmnx >= 2.0
        return ox.graph_from_bbox(bbox=(west, south, east, north), network_type=travel_mode, simplify=True)
    except TypeError:  # osmnx 1.x
        return ox.graph_from_bbox(north, south, east, west, network_type=travel_mode, simplify=True)


def _load_pickled_or_build(path: str, build) -> nx.MultiDiGraph:
    # Pickle loads 5-10x faster than GraphML. Only ever load pickles this app wrote itself.
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    G = build()
    try:
        with open(path, "wb") as f:
            pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass
    return G


def get_region_graph(travel_mode: str) -> GraphBundle:
    """Returns the in-memory region graph; downloads it only the very first time."""
    if travel_mode in _GRAPHS:
        return _GRAPHS[travel_mode]
    with _GRAPH_LOCK:
        if travel_mode not in _GRAPHS:
            west, south, east, north = REGION_BBOX
            path = os.path.join(CACHE_DIR, f"region_{travel_mode}_{west}_{south}_{east}_{north}.pkl")
            G = _load_pickled_or_build(path, lambda: _download_graph(west, south, east, north, travel_mode))
            _GRAPHS[travel_mode] = GraphBundle(G)
    return _GRAPHS[travel_mode]


def preload_graphs(modes=VALID_MODES) -> None:
    """Call once when the Flask app starts so the first user request is fast too."""
    for mode in modes:
        get_region_graph(mode)


def _load_corridor_graph(start_coords, end_coords, travel_mode) -> GraphBundle:
    """Fallback for trips outside REGION_BBOX (slow the first time for each new trip)."""
    lat_span = abs(end_coords[0] - start_coords[0])
    lon_span = abs(end_coords[1] - start_coords[1])
    lat_pad = min(0.035, max(0.015, lat_span * 0.2))
    lon_pad = min(0.035, max(0.015, lon_span * 0.2))

    north = round(max(start_coords[0], end_coords[0]) + lat_pad, 3)
    south = round(min(start_coords[0], end_coords[0]) - lat_pad, 3)
    east = round(max(start_coords[1], end_coords[1]) + lon_pad, 3)
    west = round(min(start_coords[1], end_coords[1]) - lon_pad, 3)

    digest = hashlib.md5(f"{travel_mode}:{south}:{west}:{north}:{east}".encode()).hexdigest()[:12]
    path = os.path.join(CACHE_DIR, f"corridor_{travel_mode}_{digest}.pkl")
    G = _load_pickled_or_build(path, lambda: _download_graph(west, south, east, north, travel_mode))
    return GraphBundle(G)


def _graph_for_trip(start_coords, end_coords, travel_mode) -> GraphBundle:
    bundle = get_region_graph(travel_mode)
    if travel_mode == "train":
        return bundle  # rail is only loaded for the region; the snap step reports if no line is near
    if bundle.contains(*start_coords) and bundle.contains(*end_coords):
        return bundle
    return _load_corridor_graph(start_coords, end_coords, travel_mode)


# ---------------------------------------------------------------- hazard scoring (unchanged logic)

def evaluate_road_hazard(
    image_path: str | None,
    confidence_threshold: float = 0.5,
    time_of_day: str = "night",
) -> dict:
    """Evaluates both potholes and obstacles into a combined routing penalty multiplier."""
    time_of_day = time_of_day.lower().strip()
    if time_of_day not in VALID_TIMES:
        time_of_day = "night"

    if not image_path or not os.path.exists(image_path):
        return {
            "has_hazard": False, "has_pothole": False, "pothole_count": 0,
            "has_obstacle": False, "obstacle_count": 0, "obstacle_types": [],
            "count": 0, "penalty_factor": 1.0, "severity": "none",
            "max_confidence": 0.0, "time_of_day": time_of_day,
            "potholes": [], "obstacles": [], "predictions": [],
        }

    detection = _cached_detect_road_hazards(image_path, confidence_threshold=confidence_threshold)
    pothole_count = int(detection.get("pothole_count", 0) or 0)
    obstacle_count = int(detection.get("obstacle_count", 0) or 0)
    obstacle_types = detection.get("obstacle_types", []) or []
    potholes = detection.get("potholes", []) or []
    obstacles = detection.get("obstacles", []) or []
    predictions = detection.get("predictions", []) or []

    has_pothole = pothole_count > 0
    has_obstacle = obstacle_count > 0
    has_hazard = has_pothole or has_obstacle
    total_count = pothole_count + obstacle_count

    max_conf = max((float(p.get("confidence", 0.0) or 0.0) for p in predictions), default=0.0)

    if not has_hazard:
        penalty_factor = 1.0
        severity = "clear"
    else:
        pothole_extra = 0.0
        if pothole_count == 1:
            pothole_extra = 1.5
        elif pothole_count >= 2:
            pothole_extra = 3.0 + (pothole_count - 2) * 1.0
        obstacle_extra = obstacle_count * 1.1 if has_obstacle else 0.0
        raw_penalty = 1.0 + pothole_extra + obstacle_extra

        time_adj = 1.15 if time_of_day == "night" else 0.85
        penalty_factor = round(max(1.25, raw_penalty * time_adj), 2)
        severity = "moderate" if (total_count == 1 and penalty_factor < 2.5) else "high"

    return {
        "has_hazard": has_hazard, "has_pothole": has_pothole, "pothole_count": pothole_count,
        "has_obstacle": has_obstacle, "obstacle_count": obstacle_count,
        "obstacle_types": obstacle_types, "count": total_count,
        "penalty_factor": penalty_factor, "severity": severity,
        "max_confidence": round(max_conf, 4), "time_of_day": time_of_day,
        "potholes": potholes, "obstacles": obstacles, "predictions": predictions,
    }


# ---------------------------------------------------------------- routing

def _astar_heuristic(G: nx.MultiDiGraph, dest: int):
    dlat, dlon = G.nodes[dest]["y"], G.nodes[dest]["x"]

    def h(n, _target):
        return _haversine_km(G.nodes[n]["y"], G.nodes[n]["x"], dlat, dlon) * 1000.0
    return h


def plan_hazard_aware_route(
    start_coords: tuple[float, float],
    end_coords: tuple[float, float],
    hazard_image_path: str | None = None,
    confidence_threshold: float = 0.5,
    place: str = DEFAULT_PLACE,
    travel_mode: str = "drive",
    time_of_day: str = "night",
    hazard_radius_m: float = 180.0,
    speed_kmh: float | None = None,
) -> dict:
    """Computes baseline vs. hazard-aware route for drive/walk across morning/night."""
    travel_mode = travel_mode.lower().strip()
    time_of_day = time_of_day.lower().strip()
    if travel_mode not in VALID_MODES:
        raise ValueError(f"travel_mode must be one of {VALID_MODES}")
    if time_of_day not in VALID_TIMES:
        raise ValueError(f"time_of_day must be one of {VALID_TIMES}")

    effective_speed_kmh = float(speed_kmh) if speed_kmh is not None else _default_speed_kmh(travel_mode, time_of_day)

    direct_km = round(_haversine_km(start_coords[0], start_coords[1], end_coords[0], end_coords[1]), 2)

    if travel_mode == "train":
        return _plan_train_route(start_coords, end_coords, place, time_of_day, direct_km)

    hazard = evaluate_road_hazard(hazard_image_path, confidence_threshold=confidence_threshold, time_of_day=time_of_day)

    # Scale the pothole penalty by how much potholes matter for this mode (bikes feel them most).
    sensitivity = HAZARD_SENSITIVITY.get(travel_mode, 1.0)
    if hazard["has_hazard"]:
        hazard = dict(hazard, penalty_factor=round(1.0 + (float(hazard["penalty_factor"]) - 1.0) * sensitivity, 2))

    bundle = _graph_for_trip(start_coords, end_coords, travel_mode)
    G = bundle.G

    orig_node = bundle.nearest_node(*start_coords)
    dest_node = bundle.nearest_node(*end_coords)
    heuristic = _astar_heuristic(G, dest_node)

    # A* with a straight-line heuristic explores far fewer nodes than plain Dijkstra.
    baseline_nodes = nx.astar_path(G, orig_node, dest_node, heuristic=heuristic, weight="length")
    baseline_dist_m = _path_length_meters(G, baseline_nodes)

    mid_node = baseline_nodes[len(baseline_nodes) // 2]
    hazard_lat = float(G.nodes[mid_node]["y"])
    hazard_lon = float(G.nodes[mid_node]["x"])

    penalized: set[tuple[int, int]] = set()
    penalty = float(hazard["penalty_factor"])
    if hazard["has_hazard"] and penalty > 1.0:
        penalized = bundle.edges_near(hazard_lat, hazard_lon, hazard_radius_m)

    def _safe_edge_weight(u, v, keydict):
        # On a MultiDiGraph, NetworkX passes {key: attr_dict} for all parallel edges u->v.
        base = min(float(d.get("length", 1.0)) for d in keydict.values())
        return base * penalty if (u, v) in penalized else base

    if penalized:
        safe_nodes = nx.astar_path(G, orig_node, dest_node, heuristic=heuristic, weight=_safe_edge_weight)
    else:
        safe_nodes = baseline_nodes  # nothing to avoid, so no second search needed
    safe_dist_m = _path_length_meters(G, safe_nodes)

    baseline_km = round(baseline_dist_m / 1000.0, 2)
    safe_km = round(safe_dist_m / 1000.0, 2)
    diff_km = round(safe_km - baseline_km, 2)
    detour_pct = round(((safe_dist_m - baseline_dist_m) / baseline_dist_m) * 100.0, 1) if baseline_dist_m > 0 else 0.0
    est_minutes = round((safe_km / effective_speed_kmh) * 60.0, 1) if effective_speed_kmh > 0 else 0.0

    return {
        "place": place,
        "travel_mode": travel_mode,
        "time_of_day": time_of_day,
        "assumed_speed_kmh": effective_speed_kmh,
        "hazard": hazard,
        "hazard_zone": {
            "lat": round(hazard_lat, 6),
            "lon": round(hazard_lon, 6),
            "radius_m": hazard_radius_m,
            "penalized_edge_count": len(penalized),
        },
        "baseline_distance_km": baseline_km,
        "safe_distance_km": safe_km,
        "distance_diff_km": diff_km,
        "detour_percent": detour_pct,
        "est_minutes": est_minutes,
        "est_night_minutes": est_minutes if time_of_day == "night" else None,
        "baseline_coords": _path_coords(G, baseline_nodes),
        "safe_coords": _path_coords(G, safe_nodes),
        "direct_crow_km": direct_km,
    }


def _plan_train_route(start_coords, end_coords, place, time_of_day, direct_km) -> dict:
    """Walk to the nearest connected rail line, ride along the tracks, walk to the destination.
    Potholes don't affect trains, so no detection is run (this also saves Roboflow credits)."""
    bundle = get_region_graph("train")
    G = bundle.G
    orig_node, dest_node, walk_start_m, walk_end_m = bundle.snap_pair_same_component(
        start_coords, end_coords, RAIL_MAX_ACCESS_M
    )
    if orig_node == dest_node:
        raise ValueError("Start and destination are next to the same point on the railway. Walk or take a bike instead.")

    rail_nodes = nx.astar_path(G, orig_node, dest_node, heuristic=_astar_heuristic(G, dest_node), weight="length")
    rail_m = _path_length_meters(G, rail_nodes)
    rail_km = round(rail_m / 1000.0, 2)
    access_km = round((walk_start_m + walk_end_m) / 1000.0, 2)

    wait_min = RAIL_WAIT_MIN.get(time_of_day, 10.0)
    est_minutes = round(rail_km / RAIL_SPEED_KMH * 60.0 + access_km / WALK_SPEED_KMH * 60.0 + wait_min, 1)

    coords = _path_coords(G, rail_nodes)
    no_hazard = evaluate_road_hazard(None, time_of_day=time_of_day)

    return {
        "place": place,
        "travel_mode": "train",
        "time_of_day": time_of_day,
        "assumed_speed_kmh": RAIL_SPEED_KMH,
        "hazard": no_hazard,
        "hazard_zone": None,
        "baseline_distance_km": rail_km,
        "safe_distance_km": rail_km,
        "distance_diff_km": 0.0,
        "detour_percent": 0.0,
        "est_minutes": est_minutes,
        "est_night_minutes": est_minutes if time_of_day == "night" else None,
        "baseline_coords": coords,
        "safe_coords": coords,
        "direct_crow_km": direct_km,
        "rail": {
            "board_lat": float(G.nodes[orig_node]["y"]),
            "board_lon": float(G.nodes[orig_node]["x"]),
            "alight_lat": float(G.nodes[dest_node]["y"]),
            "alight_lon": float(G.nodes[dest_node]["x"]),
            "walk_to_rail_km": round(walk_start_m / 1000.0, 2),
            "walk_from_rail_km": round(walk_end_m / 1000.0, 2),
            "rail_km": rail_km,
            "wait_minutes": wait_min,
        },
    }