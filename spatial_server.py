#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spatial server — combined build (v2)
- Weather station coords endpoint + panel (/api/weather_station/coords)
- Node inspector, selection highlight, Copy JSON
- Play/Pause polling, persistent trails (localStorage)
- Health badge via /__diag
- Fit to Nodes, Reset Camera, smooth interpolation, filtered legend, status HUD
- Server-side motion loop with restriction to movable types (humans, drones)
- Agent-driven motion:
    * POST /api/agent/move  {id, target:{x,y,z}, speed}
    * POST /api/agent/stop  {id}
    * GET  /api/agent/state
- Start/Stop Motion buttons
- /api/nudge/<node_id> retained for ad-hoc nudges
"""
import json
import logging
import traceback
import threading
import time
import math
from typing import Dict, Any

from flask import Flask, jsonify, request

import spatial_intelligence_engine as sie

# ---- Profiles (what “kind” of app we are right now) ----
from enum import Enum
class Profile(str, Enum):
    DELIVERY = "delivery"                 # on-demand drone-based delivery
    MONITORING = "monitoring"             # params sensing + decisions
    SURVEILLANCE = "surveillance"         # 3D region multi-domain patrol/protection
    DISASTER_COMMS = "disaster_comms"     # broadcast/mesh comms
    SEARCH = "search"                     # human/animal search (grid/waypoints)

CURRENT_PROFILE: Profile = Profile.MONITORING  # default

def set_profile(p: str):
    global CURRENT_PROFILE
    try:
        CURRENT_PROFILE = Profile(p)
        return True, CURRENT_PROFILE.value
    except Exception:
        return False, CURRENT_PROFILE.value

def get_profile() -> str:
    return CURRENT_PROFILE.value


app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# ----------------------------- Engine init ---------------------------------
SCENE_SCALE = 1.0  # engine meters == scene units

def _json_error(e: Exception):
    logging.exception("API error")
    return jsonify({"ok": False, "error": str(e), "trace": traceback.format_exc()}), 500

def ensure_nodes(_engine):
    """Seed a tiny network if empty (idempotent-ish)."""
    if getattr(_engine, "nodes", None) and len(_engine.nodes) > 0:
        return
    try:
        ws = sie.create_sample_weather_node("ws_001", sie.Position3D(100, 0, 0))
    except Exception:
        ws = sie.SpatialNode("ws_001", sie.EntityType.ARTIFACT, sie.Position3D(100, 0, 0))
        try:
            ws.functions = [sie.NodeFunction.SENSOR]
        except Exception:
            ws.functions = ["sensor"]
    _engine.register_node(ws)

    plant = sie.SpatialNode("plant_001", sie.EntityType.PLANT, sie.Position3D(25, 0, 5))
    try:
        plant.functions = [sie.NodeFunction.SENSOR]
    except Exception:
        plant.functions = ["sensor"]
    _engine.register_node(plant)

    human = sie.SpatialNode("human_001", sie.EntityType.HUMAN, sie.Position3D(10, 10, 1))
    _engine.register_node(human)

    drone = sie.SpatialNode("drone_001", sie.EntityType.DRONE, sie.Position3D(15, 12.5, 5))
    _engine.register_node(drone)

try:
    monitoring_area = sie.BoundingBox3D(sie.Position3D(0,0,0), sie.Position3D(1000,1000,200))
    engine = sie.SpatialIntelligenceEngine(monitoring_area)
    ensure_nodes(engine)
except Exception as e:
    engine = None
    INIT_ERR = repr(e)

# ------------------ Move agent + motion policy ------------------
MOVABLE_TYPES = {"human", "drone"}   # plants & weather station won't drift
AGENTS: Dict[str, Dict[str, Any]] = {}  # node_id -> {"target":(x,y,z), "speed":m/s}
# ---- Mission Engine ----------------------------------------------------------
import uuid
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

@dataclass
class Mission:
    id: str
    type: str           # "delivery" | "patrol" | "search" | "monitor"
    node_id: str        # executor (e.g., drone_001 or human_001)
    params: dict
    state: str = "queued"  # queued|running|done|canceled|error
    created_ts: float = field(default_factory=time.time)
    updated_ts: float = field(default_factory=time.time)
    cursor: dict = field(default_factory=dict)  # internal progress

class MissionManager:
    def __init__(self):
        self._missions: Dict[str, Mission] = {}
        self._lock = threading.Lock()

    def create(self, mtype: str, node_id: str, params: dict) -> Mission:
        mid = uuid.uuid4().hex[:8]
        m = Mission(id=mid, type=mtype, node_id=node_id, params=params or {})
        with self._lock:
            self._missions[mid] = m
        return m

    def list(self) -> List[dict]:
        with self._lock:
            return [self._to_dict(m) for m in self._missions.values()]

    def get(self, mid: str) -> Optional[Mission]:
        with self._lock:
            return self._missions.get(mid)

    def cancel(self, mid: str) -> bool:
        with self._lock:
            m = self._missions.get(mid)
            if not m: return False
            m.state = "canceled"; m.updated_ts = time.time()
            # also clear agent if used
            AGENTS.pop(m.node_id, None)
            return True

    def tick(self, dt: float):
        # Called from _motion_loop
        with self._lock:
            for m in list(self._missions.values()):
                try:
                    if m.state in ("done", "canceled", "error"):
                        continue
                    self._advance(m, dt)
                except Exception:
                    m.state = "error"; m.updated_ts = time.time()

    def _advance(self, m: Mission, dt: float):
        n = engine.nodes.get(m.node_id) if engine else None
        if not n:
            m.state = "error"; m.updated_ts = time.time(); return

        t = m.type
        if t == "delivery":
            # params: {from, to, speed}
            src = engine.nodes.get(m.params.get("from", ""))
            dst = engine.nodes.get(m.params.get("to", ""))
            if not src or not dst:
                m.state = "error"; m.updated_ts = time.time(); return
            # go src -> dst
            phase = m.cursor.get("phase", "to_src")
            if phase == "to_src":
                self._goto_node(m, n, src, m.params.get("speed", 2.0))
                if self._near(n, src):
                    m.cursor["phase"] = "to_dst"
            elif phase == "to_dst":
                self._goto_node(m, n, dst, m.params.get("speed", 2.0))
                if self._near(n, dst):
                    m.state = "done"
            m.updated_ts = time.time()

        elif t == "patrol":
            # params: {waypoints:[{x,y,z},...], loop, speed}
            wps = m.params.get("waypoints") or []
            if not wps:
                m.state = "error"; m.updated_ts = time.time(); return
            i = int(m.cursor.get("i", 0))
            if i >= len(wps):
                if m.params.get("loop", False):
                    i = 0
                else:
                    m.state = "done"; m.updated_ts = time.time(); return
            m.cursor["i"] = i
            tgt = wps[i]
            self._goto_xyz(m, n, tgt, m.params.get("speed", 1.5))
            if self._near_xyz(n, tgt):
                m.cursor["i"] = i + 1
            m.updated_ts = time.time()

        elif t == "search":
            # params: {area:{min:{}, max:{}}, grid:{nx,ny}, altitude, speed}
            area = m.params.get("area") or {}
            bbmin = area.get("min") or {}
            bbmax = area.get("max") or {}
            nx = int((m.params.get("grid") or {}).get("nx", 3))
            ny = int((m.params.get("grid") or {}).get("ny", 3))
            alt = float(m.params.get("altitude", 8.0))
            speed = float(m.params.get("speed", 2.0))
            # lazily build serpentine waypoints
            if "wps" not in m.cursor:
                xs = [bbmin.get("x", -20) + (bbmax.get("x", 20)-bbmin.get("x", -20))*i/(max(nx-1,1)) for i in range(nx)]
                ys = [bbmin.get("y", -20) + (bbmax.get("y", 20)-bbmin.get("y", -20))*j/(max(ny-1,1)) for j in range(ny)]
                wps = []
                for j, y in enumerate(ys):
                    row = [{"x":x, "y":y, "z":alt} for x in (xs if j%2==0 else list(reversed(xs)))]
                    wps.extend(row)
                m.cursor["wps"] = wps
                m.cursor["k"] = 0
            wps = m.cursor["wps"]; k = int(m.cursor.get("k", 0))
            if k >= len(wps): m.state="done"; m.updated_ts=time.time(); return
            self._goto_xyz(m, n, wps[k], speed)
            if self._near_xyz(n, wps[k]): m.cursor["k"] = k+1
            m.updated_ts = time.time()

        elif t == "monitor":
            # params: {targets:[node_id], rules:[{if:{…}, then:{…}}]}
            # “collective awareness” would publish events; here we evaluate simple rules locally
            # Example if: {"type":"distance_lt","a":"drone_001","b":"human_001","d":10}
            for rule in (m.params.get("rules") or []):
                if self._eval_if(rule.get("if") or {}):
                    self._apply_then(rule.get("then") or {})
            m.state = "running"; m.updated_ts = time.time()  # continuous

        else:
            m.state = "error"; m.updated_ts = time.time()

    # ——— helpers ———
    def _goto_node(self, m: Mission, n, target_node, speed: float):
        tx,ty,tz = _get_xyz(target_node)
        AGENTS[m.node_id] = {"target": (tx,ty,tz), "speed": max(0.05, speed)}
        _start_motion()

    def _goto_xyz(self, m: Mission, n, tgt: dict, speed: float):
        tx,ty,tz = float(tgt["x"]), float(tgt["y"]), float(tgt["z"])
        AGENTS[m.node_id] = {"target": (tx,ty,tz), "speed": max(0.05, speed)}
        _start_motion()

    def _near(self, n, target_node, eps=0.4):
        x,y,z = _get_xyz(n); tx,ty,tz = _get_xyz(target_node)
        return ( (x-tx)**2 + (y-ty)**2 + (z-tz)**2 ) ** 0.5 < eps

    def _near_xyz(self, n, t: dict, eps=0.4):
        x,y,z = _get_xyz(n); tx,ty,tz = float(t["x"]),float(t["y"]),float(t["z"])
        return ( (x-tx)**2 + (y-ty)**2 + (z-tz)**2 ) ** 0.5 < eps

    def _eval_if(self, cond: dict) -> bool:
        t = cond.get("type")
        if t == "distance_lt":
            a = engine.nodes.get(cond.get("a","")); b = engine.nodes.get(cond.get("b",""))
            if not a or not b: return False
            ax,ay,az = _get_xyz(a); bx,by,bz = _get_xyz(b)
            d = ((ax-bx)**2+(ay-by)**2+(az-bz)**2)**0.5
            return d < float(cond.get("d", 10))
        if t == "profile_is":
            return get_profile() == cond.get("value")
        # Add more predicates easily
        return False

    def _apply_then(self, action: dict):
        t = action.get("type")
        if t == "agent_move":
            nid = action.get("id"); tgt = action.get("target") or {}; sp = float(action.get("speed", 1.0))
            if nid in engine.nodes and _display_type_from_node(engine.nodes[nid]) in MOVABLE_TYPES:
                tx,ty,tz = float(tgt["x"]),float(tgt["y"]),float(tgt["z"])
                AGENTS[nid] = {"target": (tx,ty,tz), "speed": max(0.05, sp)}
                _start_motion()
        if t == "broadcast":
            EVENT_BUS.publish(action.get("topic","info"), action.get("payload", {}))
        # Extend with “alert”, “record”, “geo-fence”, “dispatch” etc.

MISSIONS = MissionManager()

# ----------------------------- Helpers -------------------------------------
def _pos_to_array(p: Dict[str, Any]):
    return [float(p.get("x", 0.0)) * SCENE_SCALE,
            float(p.get("y", 0.0)) * SCENE_SCALE,
            float(p.get("z", 0.0)) * SCENE_SCALE]

def _map_display_type(nd: Dict[str, Any]) -> str:
    funcs   = set(nd.get("functions", []))
    domains = set(nd.get("domains", []))
    et      = str(nd.get("entity_type", "unknown")).lower()
    if "human" in et:  return "human"
    if "drone" in et:  return "drone"
    if "plant" in et:  return "plant"
    if "artifact" in et and (("weather_monitor" in funcs) or ("weather" in funcs)): return "weather_station"
    if "sensor" in funcs or "sensor" in et: return "sensor"
    if "cognitive" in domains: return "cognitive_node"
    if "resource" in funcs or "informant" in funcs: return "data_hub"
    return "unknown"

def _display_type_from_node(n) -> str:
    try:
        d = n.to_dict() if hasattr(n, "to_dict") else {}
    except Exception:
        d = {}
    return _map_display_type(d)

def _get_xyz(n):
    try:
        d = n.to_dict() if hasattr(n, "to_dict") else {}
        p = d.get("position", {}) or {}
        return float(p.get("x", 0.0)), float(p.get("y", 0.0)), float(p.get("z", 0.0))
    except Exception:
        pos = getattr(n, "position", None)
        if pos and hasattr(pos, "__dict__"):
            return float(getattr(pos, "x", 0.0)), float(getattr(pos, "y", 0.0)), float(getattr(pos, "z", 0.0))
        return 0.0, 0.0, 0.0

def _set_xyz(n, x, y, z):
    try:
        if hasattr(n, "position") and hasattr(sie, "Position3D"):
            try:
                n.position = sie.Position3D(float(x), float(y), float(z))
                return True
            except Exception:
                pass
        pos = getattr(n, "position", None)
        if pos is not None:
            if hasattr(pos, "x"): setattr(pos, "x", float(x))
            if hasattr(pos, "y"): setattr(pos, "y", float(y))
            if hasattr(pos, "z"): setattr(pos, "z", float(z))
            return True
        if hasattr(n, "set_position"):
            n.set_position(float(x), float(y), float(z))
            return True
    except Exception:
        pass
    return False

# ----------------------------- Motion engine (server-side) ------------------
MOTION_ENABLED = False
_motion_thread = None
_motion_lock = threading.Lock()

def _motion_loop():
    last = time.monotonic()
    while True:
        with _motion_lock:
            if not MOTION_ENABLED:
                break

        now = time.monotonic()

        dt = max(1e-3, min(0.5, now - last))
        last = now

        # Drive missions each tick (even if MOTION_ENABLED is false, missions may still manage agents)
        try:
            MISSIONS.tick(dt)
        except Exception:
            pass


        try:
            if engine is not None and getattr(engine, "nodes", None):
                # 1) Agent-driven motion
                finished = []
                for nid, agent in list(AGENTS.items()):
                    n = engine.nodes.get(nid)
                    if not n:
                        finished.append(nid); continue
                    x, y, z = _get_xyz(n)
                    tx, ty, tz = agent["target"]
                    speed = float(agent.get("speed", 1.0))
                    dx, dy, dz = tx - x, ty - y, tz - z
                    dist = (dx*dx + dy*dy + dz*dz) ** 0.5
                    if dist < 0.05:
                        _set_xyz(n, tx, ty, tz)
                        finished.append(nid)
                    else:
                        step = min(dist, speed * dt)
                        if dist > 0:
                            nx = x + dx * (step / dist)
                            ny = y + dy * (step / dist)
                            nz = z + dz * (step / dist)
                            _set_xyz(n, nx, ny, nz)
                for nid in finished:
                    AGENTS.pop(nid, None)

                # 2) Gentle drift for movable types without active agent
                t = now
                for nid, n in engine.nodes.items():
                    if nid in AGENTS:
                        continue
                    dtype = _display_type_from_node(n)
                    if dtype not in MOVABLE_TYPES:
                        continue
                    x, y, z = _get_xyz(n)
                    key = (hash(nid) & 0xFFFF) / 65535.0
                    nx = x + math.sin(t * 0.7 + key) * 0.02
                    ny = y + math.cos(t * 0.5 + key) * 0.015
                    nz = max(0.0, z + math.sin(t * 0.6 + key) * 0.01)
                    _set_xyz(n, nx, ny, nz)

            time.sleep(0.05)
        except Exception:
            time.sleep(0.1)

def _start_motion():
    global MOTION_ENABLED, _motion_thread
    with _motion_lock:
        if MOTION_ENABLED:
            return
        MOTION_ENABLED = True
        _motion_thread = threading.Thread(target=_motion_loop, name="motion_loop", daemon=True)
        _motion_thread.start()

def _stop_motion():
    global MOTION_ENABLED
    with _motion_lock:
        MOTION_ENABLED = False

# ----------------------------- API -----------------------------------------
@app.route("/api/status")
def api_status():
    try:
        node_count = len(getattr(engine, "nodes", {})) if engine is not None else 0
        engine_ok = engine is not None
        status = {
            "active_processes": 0,
            "engine_status": "online" if engine_ok else "error",
            "node_count": node_count,
            "uptime": 0.0,
            "motion": bool(MOTION_ENABLED),
            "agents": len(AGENTS),
        }
        status["engine"] = "online" if status["engine_status"] == "online" else "error"
        return jsonify(status)
    except Exception as e:
        return _json_error(e)

@app.route("/api/nodes")
def api_nodes():
    try:
        if engine is None:
            raise RuntimeError("Engine not initialized")
        out = []
        for n in engine.nodes.values():
            d = n.to_dict() if hasattr(n, "to_dict") else {}
            p = d.get("position", {}) or {}

            # enrich with optional fields
            extra = {}
            lat = getattr(n, "lat", None)
            lon = getattr(n, "lon", None)
            alt = getattr(n, "alt", None)
            md = getattr(n, "metadata", None)
            if isinstance(md, dict):
                lat = md.get("lat", lat)
                lon = md.get("lon", lon)
                alt = md.get("alt", alt)
            if lat is not None and lon is not None:
                extra["geo"] = {"lat": float(lat), "lon": float(lon), "alt": float(alt or 0.0)}
            if "last_update" in d:  extra["last_update"] = d["last_update"]
            if "nearby_nodes" in d: extra["nearby_count"] = len(d.get("nearby_nodes") or [])
            if "velocity" in d:     extra["velocity"] = d["velocity"]

            payload = {
                "id": d.get("node_id", ""),
                "position": _pos_to_array(p),
                "entity_type": _map_display_type(d),
                "status": "active" if d.get("is_active", True) else "idle",
                "connections": len(d.get("nearby_nodes", [])),
            }
            agent = AGENTS.get(payload["id"])
            if agent:
                payload["agent"] = {
                    "active": True,
                    "target": [float(agent["target"][0]), float(agent["target"][1]), float(agent["target"][2])],
                    "speed": float(agent.get("speed", 1.0))
                }
            else:
                payload["agent"] = {"active": False}

            payload.update(extra)
            out.append(payload)
        return jsonify({"nodes": out})
    except Exception as e:
        return _json_error(e)

@app.route("/api/weather_station/coords", methods=["POST"])
def api_ws_coords():
    try:
        if engine is None: raise RuntimeError("Engine not initialized")
        data = request.get_json(force=True) or {}
        lat = float(data.get("lat"))
        lon = float(data.get("lon"))
        alt = float(data.get("alt", 0.0))
        ws = engine.nodes.get("ws_001")
        if ws is None:
            return jsonify({"ok": False, "error": "ws_001 not found"}), 404

        if hasattr(ws, "metadata"):
            md = getattr(ws, "metadata") or {}
            md.update({"lat": lat, "lon": lon, "alt": alt})
            ws.metadata = md
        else:
            setattr(ws, "lat", lat)
            setattr(ws, "lon", lon)
            setattr(ws, "alt", alt)
        return jsonify({"ok": True, "node_id": "ws_001", "lat": lat, "lon": lon, "alt": alt})
    except Exception as e:
        return _json_error(e)

@app.route("/api/motion", methods=["POST"])
def api_motion():
    try:
        data = request.get_json(force=True) or {}
        enable = bool(data.get("enable"))
        if enable:
            _start_motion()
        else:
            _stop_motion()
        return jsonify({"ok": True, "motion": enable})
    except Exception as e:
        return _json_error(e)

@app.route("/api/agent/move", methods=["POST"])
def api_agent_move():
    try:
        if engine is None: raise RuntimeError("Engine not initialized")
        data = request.get_json(force=True) or {}
        nid = str(data.get("id") or "").strip()
        tgt = data.get("target") or {}
        speed = float(data.get("speed", 1.0))
        if not nid or nid not in engine.nodes:
            return jsonify({"ok": False, "error": "node not found"}), 404
        dtype = _display_type_from_node(engine.nodes[nid])
        if dtype not in MOVABLE_TYPES:
            return jsonify({"ok": False, "error": f"type '{dtype}' is not movable"}), 400
        tx = float(tgt.get("x")); ty = float(tgt.get("y")); tz = float(tgt.get("z"))
        AGENTS[nid] = {"target": (tx, ty, tz), "speed": max(0.05, speed)}
        _start_motion()
        return jsonify({"ok": True, "id": nid, "target": [tx,ty,tz], "speed": speed})
    except Exception as e:
        return _json_error(e)

@app.route("/api/agent/stop", methods=["POST"])
def api_agent_stop():
    try:
        data = request.get_json(force=True) or {}
        nid = str(data.get("id") or "").strip()
        AGENTS.pop(nid, None)
        return jsonify({"ok": True, "id": nid})
    except Exception as e:
        return _json_error(e)

@app.route("/api/agent/state")
def api_agent_state():
    try:
        out = []
        for nid, a in AGENTS.items():
            out.append({"id": nid, "target": [float(a["target"][0]), float(a["target"][1]), float(a["target"][2])], "speed": float(a.get("speed", 1.0))})
        return jsonify({"ok": True, "agents": out})
    except Exception as e:
        return _json_error(e)

@app.route("/api/nudge/<node_id>", methods=["POST"])
def api_nudge(node_id):
    """Ad-hoc small move: {dx,dy,dz}"""
    try:
        if engine is None: raise RuntimeError("Engine not initialized")
        n = engine.nodes.get(node_id)
        if not n:
            return jsonify({"ok": False, "error": "node not found"}), 404
        data = request.get_json(force=True) or {}
        dx = float(data.get("dx", 0.0)); dy = float(data.get("dy", 0.0)); dz = float(data.get("dz", 0.0))
        x, y, z = _get_xyz(n)
        _set_xyz(n, x+dx, y+dy, z+dz)
        return jsonify({"ok": True, "id": node_id, "position": [x+dx, y+dy, z+dz]})
    except Exception as e:
        return _json_error(e)

@app.route("/api/profile", methods=["GET", "POST"])
def api_profile():
    if request.method == "GET":
        return jsonify({"ok": True, "profile": get_profile()})
    data = request.get_json(force=True) or {}
    ok, prof = set_profile(str(data.get("profile", "")))
    return (jsonify({"ok": ok, "profile": prof})
            if ok else (jsonify({"ok": False, "error": "unknown profile"}), 400))
@app.route("/__diag")
def __diag():
    try:
        return jsonify({
            "engine_is_none": engine is None,
            "engine_type": type(engine).__name__ if engine is not None else None,
            "node_count": len(getattr(engine, "nodes", {})) if engine is not None else 0,
            "motion": bool(MOTION_ENABLED),
            "agents": len(AGENTS),
        })
    except Exception as e:
        return _json_error(e)
@app.route("/api/missions", methods=["GET", "POST"])
def api_missions():
    if request.method == "GET":
        return jsonify({"ok": True, "missions": MISSIONS.list()})
    data = request.get_json(force=True) or {}
    mtype = str(data.get("type","")).strip()
    node_id = str(data.get("node_id","")).strip()
    params = data.get("params") or {}
    if not mtype or not node_id:
        return jsonify({"ok": False, "error":"type and node_id required"}), 400
    # Enforce movable for movement-centric missions
    if mtype in ("delivery","patrol","search"):
        n = engine.nodes.get(node_id)
        if not n or _display_type_from_node(n) not in MOVABLE_TYPES:
            return jsonify({"ok": False, "error":"node not movable or not found"}), 400
    m = MISSIONS.create(mtype, node_id, params)
    return jsonify({"ok": True, "mission": {"id": m.id, "type": m.type, "node_id": m.node_id, "state": m.state}})

@app.route("/api/missions/<mid>/cancel", methods=["POST"])
def api_mission_cancel(mid):
    ok = MISSIONS.cancel(mid)
    return (jsonify({"ok": True}) if ok else (jsonify({"ok": False, "error":"not found"}), 404))

# ----------------------------- UI ------------------------------------------
# ---- Event Bus ---------------------------------------------------------------
class EventBus:
    def __init__(self):
        self._events = []  # keep recent
        self._lock = threading.Lock()
        self._max = 500

    def publish(self, topic: str, payload: dict):
        with self._lock:
            self._events.append({"ts": time.time(), "topic": topic, "payload": payload})
            if len(self._events) > self._max:
                self._events = self._events[-self._max:]

    def list_since(self, ts: float):
        with self._lock:
            return [e for e in self._events if e["ts"] > ts]

EVENT_BUS = EventBus()

@app.route("/api/events", methods=["GET","POST"])
def api_events():
    if request.method == "POST":
        data = request.get_json(force=True) or {}
        EVENT_BUS.publish(str(data.get("topic","info")), data.get("payload") or {})
        return jsonify({"ok": True})
    # GET
    try:
        since = float(request.args.get("since", "0"))
    except Exception:
        since = 0.0
    return jsonify({"ok": True, "events": EVENT_BUS.list_since(since)})

@app.route("/")
def index():
    return """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Spatial Intelligence Network</title>
<style>
  html,body{margin:0;height:100%;background:#0b0f16;color:#eaeef3;font-family:system-ui,Segoe UI,Inter,sans-serif}
  #hud{position:fixed;top:12px;left:12px;background:rgba(20,26,36,.9);padding:12px 14px;border-radius:12px;z-index:1000;max-width:560px}
  #legend{margin-top:8px;display:flex;flex-wrap:wrap;gap:8px}
  .legend-item{display:flex;align-items:center;gap:8px;font-size:13px;background:#121826;padding:6px 8px;border-radius:8px}
  .legend-color{width:14px;height:14px;border-radius:3px;background:#808080}
  #toolbar{position:fixed;top:12px;right:12px;display:flex;gap:8px;z-index:1000}
  .btn{background:#162033;border:1px solid #2a3a57;color:#eaeef3;padding:8px 12px;border-radius:10px;cursor:pointer;font-weight:600}
  .btn.active{outline:2px solid #3ea0ff; box-shadow:0 0 0 2px rgba(62,160,255,.2) inset}
  #stage{position:fixed;inset:0;z-index:0;display:block}
  .status-ok{color:#27c93f;font-weight:700}
  .status-bad{color:#ff453a;font-weight:700}
  #panel{position:fixed;bottom:12px;left:12px;background:rgba(20,26,36,.9);padding:12px 14px;border-radius:12px;z-index:1000;display:flex;gap:12px;flex-wrap:wrap;align-items:flex-end}
  #panel input, #app-panel input, #app-panel select, #app-panel textarea{background:#0e1522;border:1px solid #2a3a57;color:#eaeef3;border-radius:8px;padding:6px 8px;outline:none}
  #panel input{width:110px}
  #panel .small{font-size:12px;opacity:.85}
  #inspector{position:fixed;right:12px;bottom:12px;background:rgba(20,26,36,.9);padding:12px 14px;border-radius:12px;z-index:1000;min-width:260px;max-width:380px}
  #inspector h4{margin:0 0 6px 0;font-size:14px}
  #inspector pre{white-space:pre-wrap;word-break:break-word;max-height:260px;overflow:auto;background:#0e1522;padding:8px;border-radius:8px;border:1px solid #2a3a57}

  /* App Launcher */
  #app-panel{position:fixed;right:12px;bottom:12px;background:rgba(15,19,28,.96);border:1px solid #2a3a57;border-radius:14px;padding:12px;min-width:400px;z-index:1000}
  #app-panel h3{margin:0 0 8px 0;font-size:14px;opacity:.85}
  #app-buttons{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px}
  .btn.small{padding:6px 10px;border-radius:8px;font-size:12px}
  .row{display:flex;gap:8px;margin:6px 0}
  .row > *{flex:1}
  label{font-size:12px;opacity:.85;margin-bottom:3px;display:block}
  textarea{min-height:72px;resize:vertical}
  .badge{display:inline-block;padding:2px 6px;border-radius:6px;font-size:11px;background:#162033;border:1px solid #2a3a57;margin-left:6px}
  .hidden{display:none}
</style>
</head>
<body>
<div id="hud">
  <div><strong>Engine:</strong> <span id="engine-status">…</span></div>
  <div><strong>Nodes:</strong> <span id="node-count">0</span>
    <span id="node-breakdown" class="small" style="margin-left:6px"></span>
  </div>
  <div class="small">
    <span id="last-update">—</span> • <span id="latency">—</span> •
    <span id="diag" title="/__diag">health: <span id="diag-badge">…</span></span> •
    <span class="small">agents: <span id="agent-count">0</span></span>
  </div>
  <div id="legend"></div>
</div>

<div id="panel">
  <div>
    <div class="small">Weather Station (ws_001) Geo</div>
    <input id="lat"  placeholder="lat e.g. 44.43">
    <input id="lon"  placeholder="lon e.g. 26.10">
    <input id="alt"  placeholder="alt m (opt)">
  </div>
  <button id="save-geo" class="btn">Attach Coords</button>
  <button id="pause" class="btn">Pause</button>
  <button id="resume" class="btn">Resume</button>
</div>

<div id="inspector" style="display:none">
  <h4 style="display:flex;align-items:center;justify-content:space-between">
    <span>Node</span>
    <button id="copy-json" class="btn" style="padding:4px 8px;font-size:12px">Copy JSON</button>
  </h4>
  <div id="inspector-id" class="small" style="opacity:.8">—</div>
  <pre id="inspector-json">—</pre>
</div>

<div id="toolbar">
  <button id="trails-btn" class="btn">Trails</button>
  <button id="fit-btn" class="btn">Fit to Nodes</button>
  <button id="reset-btn" class="btn">Reset Camera</button>
  <button id="start-motion" class="btn">Start Motion</button>
  <button id="stop-motion" class="btn">Stop Motion</button>
</div>

<!-- App Launcher -->
<div id="app-panel">
  <div style="display:flex;align-items:center;justify-content:space-between">
    <h3>App Launcher <span id="active-profile" class="badge">monitoring</span></h3>
    <div>
      <button id="play-btn" class="btn small">Resume Polling</button>
      <button id="pause-btn" class="btn small">Pause</button>
    </div>
  </div>

  <div id="app-buttons">
    <button class="btn small" data-profile="delivery">Delivery</button>
    <button class="btn small active" data-profile="monitoring">Monitoring</button>
    <button class="btn small" data-profile="surveillance">Surveillance</button>
    <button class="btn small" data-profile="disaster_comms">Disaster Comms</button>
    <button class="btn small" data-profile="search">Search</button>
  </div>

  <div class="row">
    <div>
      <label>Executor node (movable: human/drone)</label>
      <select id="exec-node"></select>
    </div>
    <div>
      <label>Speed (m/s)</label>
      <input id="param-speed" type="number" min="0.1" step="0.1" value="1.5"/>
    </div>
  </div>

  <div class="row">
    <div>
      <label>Filter by type</label>
      <select id="filter-type">
        <option value="">(all)</option>
        <option>human</option>
        <option>drone</option>
        <option>plant</option>
        <option>sensor</option>
        <option>weather_station</option>
        <option>cognitive_node</option>
        <option>data_hub</option>
      </select>
    </div>
    <div>
      <label>Node list (matches filter)</label>
      <select id="filtered-node"></select>
    </div>
  </div>

  <div id="form-delivery" class="section hidden">
    <div class="row">
      <div><label>Pickup (from node)</label><select id="delivery-from"></select></div>
      <div><label>Dropoff (to node)</label><select id="delivery-to"></select></div>
    </div>
    <button id="btn-create-delivery" class="btn small">Create Delivery Mission</button>
  </div>

  <div id="form-surveillance" class="section hidden">
    <div class="row">
      <div>
        <label>Waypoints (x,y,z; one per line)</label>
        <textarea id="patrol-wps">-20,-20,8
40,-20,8
40,40,8
-20,40,8</textarea>
      </div>
    </div>
    <div class="row">
      <div><label>Loop</label>
        <select id="patrol-loop"><option>true</option><option>false</option></select>
      </div>
      <div>
        <label>Speed</label>
        <input id="patrol-speed" type="number" min="0.1" step="0.1" value="1.8"/>
      </div>
    </div>
    <button id="btn-create-patrol" class="btn small">Create Patrol Mission</button>
  </div>

  <div id="form-search" class="section hidden">
    <div class="row">
      <div><label>Min (x,y)</label><input id="sr-min" type="text" value="-30,-30"/></div>
      <div><label>Max (x,y)</label><input id="sr-max" type="text" value="30,30"/></div>
    </div>
    <div class="row">
      <div><label>Grid (nx,ny)</label><input id="sr-grid" type="text" value="5,5"/></div>
      <div><label>Altitude (z)</label><input id="sr-alt" type="number" step="0.1" value="8"/></div>
    </div>
    <div class="row">
      <div><label>Speed</label><input id="sr-speed" type="number" step="0.1" value="2.2"/></div>
    </div>
    <button id="btn-create-search" class="btn small">Create Search Mission</button>
  </div>

  <div id="form-monitoring" class="section">
    <div class="row">
      <div>
        <label>Rule (JSON)</label>
        <textarea id="mon-rule">{
  "if":{"type":"distance_lt","a":"drone_001","b":"human_001","d":10},
  "then":{"type":"agent_move","id":"drone_001","target":{"x":30,"y":15,"z":6},"speed":1.2}
}</textarea>
      </div>
    </div>
    <button id="btn-create-monitor" class="btn small">Create Monitoring Mission</button>
  </div>

  <div id="form-disaster" class="section hidden">
    <div class="row">
      <div><label>Topic</label><input id="dc-topic" type="text" value="sos"/></div>
      <div><label>Payload (JSON)</label><input id="dc-payload" type="text" value='{"area":"sector-7","priority":"high"}'/></div>
    </div>
    <button id="btn-broadcast" class="btn small">Broadcast</button>
  </div>

  <div style="margin-top:8px;display:flex;gap:8px;flex-wrap:wrap">
    <button id="fit-btn-2" class="btn small">Fit to Nodes</button>
    <button id="clear-trails" class="btn small">Clear Trails</button>
  </div>
</div>

<script src="https://unpkg.com/three@0.146.0/build/three.min.js"></script>
<script src="https://unpkg.com/three@0.146.0/examples/js/controls/OrbitControls.js"></script>

<script>
const lerp = (a, b, t) => a + (b - a) * t;
const LERP_SPEED = 0.2;

let scene, camera, renderer, controls;
const nodes = new Map();
const trails = new Map();
let showTrails = false;
let polling = true;
let nodesCache = [];

const entityColors = {
  plant: 0x228b22, sensor: 0xff0000, weather_station: 0x00ffff,
  cognitive_node: 0x4169e1, data_hub: 0xffa500, human: 0xff1493, drone: 0xffff00,
  unknown: 0x888888
};
const ALLOWED_TYPES = new Set(['plant','sensor','weather_station','cognitive_node','data_hub','human','drone']);

function posToArray(p){
  if (Array.isArray(p)) return p;
  if (p && typeof p === 'object') return [Number(p.x||0), Number(p.y||0), Number(p.z||0)];
  return [0,0,0];
}

function init(){
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b0f16);
  camera = new THREE.PerspectiveCamera(60, window.innerWidth/window.innerHeight, 0.1, 5000);
  camera.position.set(120, 80, 140); camera.lookAt(0, 0, 0);

  renderer = new THREE.WebGLRenderer({ antialias:true });
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.domElement.id = 'stage';
  document.body.appendChild(renderer.domElement);

  controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = false; controls.autoRotate = false;

  const light = new THREE.DirectionalLight(0xffffff, 1.0); light.position.set(10, 20, 10); scene.add(light);
  scene.add(new THREE.AmbientLight(0xffffff, 0.35));

  const grid = new THREE.GridHelper(400, 80);
  grid.position.set(0, 0, 0);
  scene.add(grid);

  // UI buttons
  document.getElementById('trails-btn').onclick = () => {
    showTrails = !showTrails;
    document.getElementById('trails-btn').classList.toggle('active', showTrails);
    trails.forEach(tr => tr.line.visible = showTrails);
    localStorage.setItem('pt_trails_on', showTrails ? '1' : '0');
  };
  const fit = () => {
    const box = new THREE.Box3(); nodes.forEach(o => box.expandByPoint(o.mesh.position));
    if (box.isEmpty()) return;
    const size = new THREE.Vector3(); box.getSize(size);
    const center = new THREE.Vector3(); box.getCenter(center);
    const maxDim = Math.max(size.x, size.y, size.z);
    const dist = maxDim * 1.8 + 10;
    camera.position.set(center.x + dist, center.y + dist * 0.6, center.z + dist);
    camera.lookAt(center);
  };
  document.getElementById('fit-btn').onclick = fit;
  document.getElementById('fit-btn-2').onclick = fit;
  document.getElementById('reset-btn').onclick = () => { camera.position.set(120,80,140); camera.lookAt(0,0,0); };
  document.getElementById('pause').onclick = () => { polling = false; };
  document.getElementById('resume').onclick = () => { polling = true; };

  document.getElementById('save-geo').onclick = async () => {
    const lat = parseFloat(document.getElementById('lat').value);
    const lon = parseFloat(document.getElementById('lon').value);
    const alt = parseFloat(document.getElementById('alt').value || '0');
    if (Number.isFinite(lat) && Number.isFinite(lon)) {
      try {
        const r = await fetch('/api/weather_station/coords', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({lat, lon, alt})
        });
        const d = await r.json();
        alert(d.ok ? 'Weather station coordinates attached.' : ('Failed: ' + (d.error||'unknown')));
      } catch (e) { alert('Failed: ' + e); }
    } else {
      alert('Please enter valid numbers for lat & lon.');
    }
  };

  document.getElementById('start-motion').onclick = async () => {
    try { await fetch('/api/motion', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({enable:true})}); } catch {}
  };
  document.getElementById('stop-motion').onclick = async () => {
    try { await fetch('/api/motion', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({enable:false})}); } catch {}
  };

  renderer.domElement.addEventListener('pointerdown', onPick);
  document.getElementById('copy-json').onclick = async () => {
    try { await navigator.clipboard.writeText(document.getElementById('inspector-json').textContent);
      document.getElementById('copy-json').textContent = 'Copied';
      setTimeout(()=>document.getElementById('copy-json').textContent='Copy JSON', 1000);
    } catch (e) {}
  };

  showTrails = localStorage.getItem('pt_trails_on') === '1';
  document.getElementById('trails-btn').classList.toggle('active', showTrails);

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth/window.innerHeight; camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  fetchStatus();
  setInterval(() => { if (polling) { fetchStatus(); fetchData(); } }, 600);
  animate();
  updateDiagBadge();
  setInterval(updateDiagBadge, 3000);

  // App Launcher wiring
  wireAppLauncher();
}

function updateDiagBadge(){
  fetch('/__diag').then(r=>r.json()).then(d=>{
    const badge = document.getElementById('diag-badge');
    const ok = d && d.engine_is_none === false;
    badge.textContent = ok ? 'ok' : 'error';
    badge.className = ok ? 'status-ok' : 'status-bad';
    document.getElementById('agent-count').textContent = (d && typeof d.agents === 'number') ? d.agents : 0;
  }).catch(()=>{
    const badge = document.getElementById('diag-badge');
    badge.textContent = 'error';
    badge.className = 'status-bad';
  });
}

async function fetchStatus(){
  try {
    const r = await fetch('/api/status'); const d = await r.json();
    const ok = (d.engine || d.engine_status || '').toString().toLowerCase() === 'online';
    const el = document.getElementById('engine-status');
    el.textContent = ok ? 'online' : 'error';
    el.className = ok ? 'status-ok' : 'status-bad';
    document.getElementById('node-count').textContent = d.node_count ?? 0;
    if (typeof d.agents === 'number') document.getElementById('agent-count').textContent = d.agents;
  } catch {
    const el = document.getElementById('engine-status');
    el.textContent = 'error'; el.className = 'status-bad';
  }
}

async function fetchData(){
  try {
    const start = performance.now();
    const r = await fetch('/api/nodes'); const d = await r.json();
    updateNodes(d.nodes || []);
    const latency = Math.round(performance.now() - start);
    document.getElementById('latency').textContent = 'latency ' + latency + ' ms';
    document.getElementById('last-update').textContent = 'updated ' + new Date().toLocaleTimeString();

    const counts = {};
    (d.nodes || []).forEach(n => { const t = n.entity_type || 'unknown'; counts[t] = (counts[t] || 0) + 1; });
    const order = ['weather_station','plant','sensor','cognitive_node','data_hub','human','drone'];
    const line = order.filter(k => counts[k]).map(k => k + ':' + counts[k]).join('  ');
    document.getElementById('node-breakdown').textContent = line;
  } catch (e) {}
}

function updateNodes(list){
  const legend = document.getElementById('legend');
  legend.innerHTML = '';
  const typesPresent = new Set();

  list.forEach(n => {
    const id = n.id || n.node_id || 'unknown';
    const target = posToArray(n.position);
    const type = n.entity_type || 'unknown';
    if (!ALLOWED_TYPES.has(type)) return;
    typesPresent.add(type);

    if (!nodes.has(id)){
      const color = entityColors[type] || entityColors.unknown;
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(0.8,0.8,0.8), new THREE.MeshStandardMaterial({ color }));
      mesh.position.set(target[0], target[1], target[2]);
      mesh.userData = { id, type };
      scene.add(mesh);
      nodes.set(id, { mesh, lastPos: new THREE.Vector3().fromArray(target), targetPos: new THREE.Vector3().fromArray(target), type, raw: n });

      if (!trails.has(id)){
        const line = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ transparent:true, opacity:0.5 }));
        line.visible = showTrails; scene.add(line);
        const init = new THREE.Vector3().fromArray(target);
        trails.set(id, { line, points: [init.clone()] });
        line.geometry.setFromPoints(trails.get(id).points);
      }
    } else {
      const obj = nodes.get(id);
      obj.type = type; obj.raw = n;
      obj.targetPos.set(target[0], target[1], target[2]);
    }
  });

  const allowed = ['plant','sensor','weather_station','cognitive_node','data_hub','human','drone'];
  for (const t of allowed){
    if (!typesPresent.has(t)) continue;
    const colorHex = new THREE.Color(entityColors[t] || entityColors.unknown).getHexString();
    const el = document.createElement('div');
    el.className = 'legend-item';
    el.innerHTML = '<div class="legend-color" style="background:#'+colorHex+'"></div><span>'+t+'</span>';
    legend.appendChild(el);
  }
}

function addTrail(id, p0, p1){
  if (!trails.has(id)){
    const line = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ transparent:true, opacity:0.5 }));
    line.visible = showTrails; scene.add(line); trails.set(id, { line, points: [] });
  }
  const tr = trails.get(id); tr.points.push(p0.clone(), p1.clone());
  const MAX_POINTS = 4000; if (tr.points.length > MAX_POINTS) tr.points.splice(0, tr.points.length - MAX_POINTS);
  tr.line.geometry.setFromPoints(tr.points);
  try {
    const packed = {}; trails.forEach((t, nid)=>{ packed[nid] = t.points.map(v=>[v.x,v.y,v.z]); });
    localStorage.setItem('pt_trails_pts', JSON.stringify(packed));
  } catch(e){}
}

let restoredTrails = false;
let selectedId = null;
let lastSelectedMesh = null;
let lastSelectedOrigEmissive = null;

function animate(){
  requestAnimationFrame(animate);

  if (!restoredTrails) {
    try {
      const raw = localStorage.getItem('pt_trails_pts');
      if (raw) {
        const packed = JSON.parse(raw);
        Object.keys(packed).forEach(id => {
          const pts = (packed[id]||[]).map(a=>new THREE.Vector3(a[0],a[1],a[2]));
          if (!trails.has(id)){
            const line = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ transparent:true, opacity:0.5 }));
            line.visible = showTrails; scene.add(line); trails.set(id, { line, points: [] });
          }
          const tr = trails.get(id);
          tr.points = pts;
          tr.line.geometry.setFromPoints(tr.points);
        });
      }
    } catch(e){}
    restoredTrails = true;
  }

  nodes.forEach((obj, id) => {
    const old = obj.lastPos.clone();
    obj.mesh.position.set(
      lerp(obj.mesh.position.x, obj.targetPos.x, LERP_SPEED),
      lerp(obj.mesh.position.y, obj.targetPos.y, LERP_SPEED),
      lerp(obj.mesh.position.z, obj.targetPos.z, LERP_SPEED)
    );
    obj.lastPos.copy(obj.mesh.position);

    if (showTrails) {
      const moved = old.distanceToSquared(obj.lastPos) > 1e-6;
      if (moved) addTrail(id, old, obj.lastPos);
    }
  });

  renderer.render(scene, camera);
}

const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();
function onPick(ev){
  const rect = renderer.domElement.getBoundingClientRect();
  mouse.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  mouse.y = - ((ev.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(mouse, camera);
  const meshes = Array.from(nodes.values()).map(o => o.mesh);
  const hits = raycaster.intersectObjects(meshes, false);
  const panel = document.getElementById('inspector');
  if (hits.length){
    const mesh = hits[0].object;
    const id = (mesh.userData && mesh.userData.id) ? mesh.userData.id : 'unknown';
    const obj = nodes.get(id);

    if (lastSelectedMesh && lastSelectedOrigEmissive){
      lastSelectedMesh.material.emissive.setHex(lastSelectedOrigEmissive);
    }
    lastSelectedMesh = mesh;
    lastSelectedOrigEmissive = (mesh.material.emissive ? mesh.material.emissive.getHex() : 0x000000);
    if (mesh.material.emissive){ mesh.material.emissive.setHex(0x333333); }

    selectedId = id;
    panel.style.display = 'block';
    document.getElementById('inspector-id').textContent = id;
    const payload = Object.assign({}, (obj ? obj.raw : {}) || {});
    const pruned = { id, entity_type: payload.entity_type, status: payload.status, position: payload.position };
    if (payload.geo) pruned.geo = payload.geo;
    if (payload.last_update) pruned.last_update = payload.last_update;
    if (typeof payload.nearby_count === 'number') pruned.nearby_count = payload.nearby_count;
    if (payload.velocity) pruned.velocity = payload.velocity;
    if (payload.agent) pruned.agent = payload.agent;
    document.getElementById('inspector-json').textContent = JSON.stringify(pruned, null, 2);
  } else {
    if (lastSelectedMesh && lastSelectedOrigEmissive){ lastSelectedMesh.material.emissive.setHex(lastSelectedOrigEmissive); }
    lastSelectedMesh = null; selectedId = null; panel.style.display = 'none';
  }
}

/* ---------- App Launcher logic (UI only; backend /api/missions not yet implemented) ---------- */

function wireAppLauncher(){
  document.querySelectorAll('#app-buttons .btn').forEach(btn=>{
    btn.onclick = async () => {
      const profile = btn.getAttribute('data-profile');
      document.getElementById('active-profile').textContent = profile;
      document.querySelectorAll('#app-buttons .btn').forEach(x=>x.classList.remove('active'));
      btn.classList.add('active');
      // reveal relevant section
      document.querySelectorAll('#app-panel .section').forEach(s=>s.classList.add('hidden'));
      if (profile==='delivery') document.getElementById('form-delivery').classList.remove('hidden');
      if (profile==='surveillance') document.getElementById('form-surveillance').classList.remove('hidden');
      if (profile==='search') document.getElementById('form-search').classList.remove('hidden');
      if (profile==='monitoring') document.getElementById('form-monitoring').classList.remove('hidden');
      if (profile==='disaster_comms') document.getElementById('form-disaster').classList.remove('hidden');
    };
  });

  document.getElementById('pause-btn').onclick = ()=>{ polling=false; };
  document.getElementById('play-btn').onclick  = ()=>{ polling=true; };

  document.getElementById('filter-type').onchange = populateNodeSelects;

  // stubs for demo buttons (backend not provided here)

  const getVal = id => document.getElementById(id).value;
  const getFloat = id => parseFloat(getVal(id));

  const post = (url, body) => fetch(url, {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify(body)
  }).then(r=>r.json());

  const notify = async (p, name) => {
    try {
      const d = await p;
      alert(d.ok ? `${name} mission created: ${d.mission.id}` : `Error: ${d.error || 'unknown'}`);
    } catch(e) { alert(`Request failed: ${e}`); }
  };

  document.getElementById('btn-create-delivery').onclick = () => {
    const node_id = getVal('exec-node');
    if (!node_id) return alert('Executor node required');
    notify(post('/api/missions', {
      type: 'delivery',
      node_id,
      params: { from: getVal('delivery-from'), to: getVal('delivery-to'), speed: getFloat('param-speed') }
    }), 'Delivery');
  };

  document.getElementById('btn-create-patrol').onclick = () => {
    const node_id = getVal('exec-node');
    if (!node_id) return alert('Executor node required');
    const wps = getVal('patrol-wps').trim().split('\\n').map(ln=>{
      const [x,y,z] = ln.split(',').map(parseFloat);
      return {x,y,z};
    });
    if (!wps.length || wps.some(p=>isNaN(p.x))) return alert('Invalid waypoints');
    notify(post('/api/missions', {
      type: 'patrol',
      node_id,
      params: { waypoints: wps, loop: getVal('patrol-loop')==='true', speed: getFloat('patrol-speed') }
    }), 'Patrol');
  };

  document.getElementById('btn-create-search').onclick = () => {
    const node_id = getVal('exec-node');
    if (!node_id) return alert('Executor node required');
    const [min_x, min_y] = getVal('sr-min').split(',').map(parseFloat);
    const [max_x, max_y] = getVal('sr-max').split(',').map(parseFloat);
    const [nx, ny] = getVal('sr-grid').split(',').map(s=>parseInt(s,10));
    if ([min_x,min_y,max_x,max_y,nx,ny].some(isNaN)) return alert('Invalid search params');
    notify(post('/api/missions', {
      type: 'search',
      node_id,
      params: {
        area: {min:{x:min_x,y:min_y}, max:{x:max_x,y:max_y}},
        grid: {nx, ny},
        altitude: getFloat('sr-alt'),
        speed: getFloat('sr-speed')
      }
    }), 'Search');
  };

  document.getElementById('btn-create-monitor').onclick = () => {
    const node_id = getVal('exec-node') || 'system';
    try {
      const rules = [JSON.parse(getVal('mon-rule'))];
      notify(post('/api/missions', { type: 'monitor', node_id, params: { rules } }), 'Monitor');
    } catch(e) { alert('Invalid Rule JSON: ' + e); }
  };

  document.getElementById('btn-broadcast').onclick = () => {
    try {
      const payload = JSON.parse(getVal('dc-payload'));
      const topic = getVal('dc-topic');
      post('/api/events', {topic, payload}).then(d => alert(d.ok ? 'Broadcast sent.' : `Error: ${d.error}`));
    } catch(e) { alert('Invalid Payload JSON: ' + e); }
  };

  refreshNodesUI();
  setInterval(()=>{ if (polling) refreshNodesUI(); }, 2000);
}

async function refreshNodesUI(){
  try{
    const r = await fetch('/api/nodes'); const d = await r.json();
    nodesCache = (d.nodes||[]).map(n => ({
      id: n.id || n.node_id || '',
      entity_type: n.entity_type || 'unknown',
      position: Array.isArray(n.position) ? n.position : [0,0,0]
    }));
    populateNodeSelects();
  }catch{}
}

function populateNodeSelects(){
  const exec = document.getElementById('exec-node');
  const ftype = document.getElementById('filter-type');
  const fnode = document.getElementById('filtered-node');
  const dfrom = document.getElementById('delivery-from');
  const dto   = document.getElementById('delivery-to');
  if (!exec || !ftype || !fnode || !dfrom || !dto) return;

  const makeOpts = (items, sel) => {
    sel.innerHTML = '';
    items.forEach(n => {
      if (!n.id) return;
      const o = document.createElement('option');
      o.value = n.id;
      o.textContent = `${n.id} (${n.entity_type})`;
      sel.appendChild(o);
    });
  };

  const movable = new Set(['human','drone']);
  const movableList = nodesCache.filter(n => movable.has(n.entity_type));
  makeOpts(movableList, exec);
  makeOpts(nodesCache, dfrom);
  makeOpts(nodesCache, dto);

  const filter = (ftype.value || '').trim();
  const filtList = filter ? nodesCache.filter(n => n.entity_type === filter) : nodesCache;
  makeOpts(filtList, fnode);
}

</script>
</body>
</html>
"""



if __name__ == "__main__":
    from waitress import serve
    serve(app, host="0.0.0.0", port=8010)
