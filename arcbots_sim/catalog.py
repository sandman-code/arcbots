"""Versioned part catalog: strict loading, compatibility checks, immutable builds.

Everything is SI. Field names carry their unit (``mass_kg``, ``pos_m``). A
missing value is always an error, never an implicit zero.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import yaml

DEFAULT_CATALOG = Path(__file__).parent / "catalog"
SCHEMA_VERSION = 1
KIND_DIRS = {
    "frame": "frames", "wheel": "wheels", "motor": "motors",
    "driver": "drivers", "battery": "batteries", "ring": "rings",
}
STATUSES = ("synthetic", "user_reported", "derived", "measured")
MOUNTS = ("fixed", "passive")
UNIT_SCALE = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254}
_ID = re.compile(r"[a-z0-9][a-z0-9_]*\Z")


class CatalogError(ValueError):
    """Invalid catalog data. The message names the part and the field."""


def _fail(part: str, field: str, why: str) -> None:
    raise CatalogError(f"{part}: {field}: {why}")


# --------------------------------------------------------------- validators
# A validator takes (value, part, field) and returns the normalized value.

def number(gt=None, ge=None, le=None):
    def check(v, part, field):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            _fail(part, field, f"expected a number, got {v!r} (write exponents as 1.0e-5)")
        v = float(v)
        if not math.isfinite(v):
            _fail(part, field, "must be finite")
        if gt is not None and not v > gt:
            _fail(part, field, f"must be > {gt}, got {v}")
        if ge is not None and not v >= ge:
            _fail(part, field, f"must be >= {ge}, got {v}")
        if le is not None and not v <= le:
            _fail(part, field, f"must be <= {le}, got {v}")
        return v
    return check


def integer(ge):
    def check(v, part, field):
        if isinstance(v, bool) or not isinstance(v, int) or v < ge:
            _fail(part, field, f"expected an integer >= {ge}, got {v!r}")
        return v
    return check


def text(v, part, field):
    if not isinstance(v, str) or not v:
        _fail(part, field, f"expected non-empty text, got {v!r}")
    return v


def choice(*options):
    def check(v, part, field):
        if v not in options:
            _fail(part, field, f"expected one of {list(options)}, got {v!r}")
        return v
    return check


def listof(item, min_len=1, exact=None):
    def check(v, part, field):
        if not isinstance(v, (list, tuple)):
            _fail(part, field, "expected a list")
        if exact is not None and len(v) != exact:
            _fail(part, field, f"expected {exact} entries, got {len(v)}")
        if len(v) < min_len:
            _fail(part, field, f"expected at least {min_len} entries")
        return [item(x, part, f"{field}[{i}]") for i, x in enumerate(v)]
    return check


def quat(v, part, field):
    q = listof(number(), exact=4)(v, part, field)
    if abs(math.sqrt(sum(x * x for x in q)) - 1.0) > 1e-6:
        _fail(part, field, "wxyz quaternion must have unit length")
    return q


@dataclass(frozen=True)
class Opt:
    """Optional field. The default is filled in and visible in the manifest."""
    check: Any
    default: Any = None


def record(fields):
    def check(v, part, field):
        prefix = f"{field}." if field else ""
        if not isinstance(v, Mapping):
            _fail(part, field or "document", "expected a mapping")
        for key in v:
            if key not in fields:
                _fail(part, f"{prefix}{key}", "unknown field")
        out = {}
        for key, spec in fields.items():
            optional = isinstance(spec, Opt)
            if key not in v:
                if not optional:
                    _fail(part, f"{prefix}{key}", "missing (a missing value is not zero)")
                if spec.default is not None:
                    out[key] = copy.deepcopy(spec.default)
                continue
            out[key] = (spec.check if optional else spec)(v[key], part, prefix + key)
        return out
    return check


vec3 = listof(number(), exact=3)
POS0, QUAT0 = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]


def inertia(v, part, field):
    out = record({k: number() for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")})(v, part, field)
    a, b, c = np.linalg.eigvalsh(inertia_matrix(out))
    if a <= 0:
        _fail(part, field, "impossible inertia tensor: not positive definite")
    if a + b < c * (1 - 1e-6):
        _fail(part, field, "impossible inertia tensor: principal moments break the triangle inequality")
    return out


def geometry(v, part, field):
    out = record({
        "type": choice("cylinder", "box", "sphere", "capsule"),
        "size_m": listof(number(gt=0)),
        "pos_m": Opt(vec3, POS0),
        "quat_wxyz": Opt(quat, QUAT0),
    })(v, part, field)
    want = {"cylinder": 2, "capsule": 2, "box": 3, "sphere": 1}[out["type"]]
    if len(out["size_m"]) != want:
        _fail(part, f"{field}.size_m", f"{out['type']} needs {want} sizes (radii and half-lengths)")
    return out


MOUNT = record({"interface": text, "pos_m": Opt(vec3, POS0), "quat_wxyz": Opt(quat, QUAT0)})
MESHES = record({
    "units": choice(*UNIT_SCALE), "pos_m": Opt(vec3, POS0), "quat_wxyz": Opt(quat, QUAT0),
    "bounds_m": listof(number(gt=0), exact=3), "visual": text, "collision_glob": Opt(text),
})
AXLE = record({"angle_deg": number(), "radius_m": number(gt=0), "z_m": number()})
SITE = record({"pos_m": vec3})

COMMON = {
    "schema_version": choice(SCHEMA_VERSION), "id": text, "revision": integer(1),
    "kind": choice(*KIND_DIRS), "source": text,
    "provenance": record({
        "default": choice(*STATUSES), "note": Opt(text, "none given"),
        "fields": Opt(lambda v, p, f: record({k: choice(*STATUSES) for k in v})(v, p, f), {}),
    }),
    "mass_kg": number(gt=0), "com_m": vec3, "inertia_kgm2": inertia,
}
SCHEMAS = {
    "frame": {
        "interfaces": record({k: text for k in ("motor", "driver", "battery", "ring")}),
        "axles": listof(AXLE, exact=3),
        "driver_mount": SITE, "battery_mount": SITE, "ring_mount": SITE,
        "friction": number(ge=0), "geometry": listof(geometry), "meshes": Opt(MESHES),
    },
    "wheel": {
        "mount": MOUNT, "radius_m": number(gt=0), "width_m": number(gt=0), "friction": number(ge=0),
        "traction": record({"mu_driven": number(gt=0), "mu_passive": number(ge=0),
                            "slip_gain_driven": number(gt=0), "slip_gain_passive": number(ge=0)}),
    },
    "motor": {
        "mount": MOUNT, "shaft_interface": text, "rated_voltage_v": number(gt=0),
        "no_load_rpm": number(gt=0), "speed_limit_radps": number(gt=0),
        "stall_torque_nm": number(gt=0), "torque_limit_nm": number(gt=0),
        "rotor_inertia_kgm2": number(gt=0), "bearing_damping_nms": number(ge=0),
        "bearing_friction_nm": number(ge=0),
    },
    "driver": {"mount": MOUNT, "voltage_drop_v": number(ge=0), "pwm_deadband": number(ge=0, le=0.5)},
    "battery": {"mount": MOUNT, "voltage_v": number(gt=0)},
    "ring": {
        "mount": MOUNT, "mounts_supported": listof(choice(*MOUNTS)), "friction": number(ge=0),
        "contact_damping_ratio": number(ge=0.1, le=2),
        "passive_bearing": record({"damping_nms": number(ge=0), "friction_nm": number(ge=0)}),
        "tube": Opt(record({
            "lobes": integer(0), "base_radius_m": number(gt=0), "lobe_center_radius_m": number(gt=0),
            "lobe_radius_m": number(gt=0), "tube_radius_m": number(gt=0),
            "row_offsets_m": listof(number()),
        })),
        "meshes": Opt(MESHES),
    },
}
TYPE = record({"schema_version": choice(SCHEMA_VERSION), "id": text, "description": text, "spin_radps": number()})
BUILD = record({
    "schema_version": choice(SCHEMA_VERSION), "id": text, "type": text, "frame": text,
    "drive": record({"wheel": text, "motor": text, "driver": text}), "battery": text,
    "ring": record({"part": text, "mount": choice(*MOUNTS)}),
})


# ------------------------------------------------------------------ helpers

def inertia_matrix(d) -> np.ndarray:
    return np.array([[d["ixx"], d["ixy"], d["ixz"]],
                     [d["ixy"], d["iyy"], d["iyz"]],
                     [d["ixz"], d["iyz"], d["izz"]]])


def freeze(v):
    if isinstance(v, Mapping):
        return MappingProxyType({k: freeze(x) for k, x in v.items()})
    return tuple(freeze(x) for x in v) if isinstance(v, (list, tuple)) else v


def thaw(v):
    if isinstance(v, Mapping):
        return {k: thaw(x) for k, x in v.items()}
    return [thaw(x) for x in v] if isinstance(v, (list, tuple)) else v


class _Loader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    keys = [loader.construct_object(k, deep=True) for k, _ in node.value]
    for k in keys:
        if keys.count(k) > 1:
            raise CatalogError(f"duplicate key {k!r}, line {node.start_mark.line + 1}")
    return yaml.SafeLoader.construct_mapping(loader, node, deep=True)


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _load_yaml(path: Path, label: str):
    try:
        return yaml.load(path.read_text(), Loader=_Loader)
    except FileNotFoundError:
        raise CatalogError(f"{label}: id: no such catalog entry ({path.parent.name}/{path.name})") from None
    except (yaml.YAMLError, CatalogError) as e:
        raise CatalogError(f"{label}: document: {e}") from None


def load_obj(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Vertices and triangulated 0-based faces of a Wavefront OBJ."""
    verts, faces = [], []
    for line in path.read_text().splitlines():
        w = line.split()
        if w and w[0] == "v":
            verts.append([float(x) for x in w[1:4]])
        elif w and w[0] == "f":
            idx = [int(x.split("/")[0]) for x in w[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.array(verts, dtype=float).reshape(-1, 3), np.array(faces, dtype=int).reshape(-1, 3)


# ----------------------------------------------------------- resolved values

@dataclass(frozen=True)
class Part:
    data: Mapping[str, Any]
    assets: Tuple[Tuple[str, str], ...] = ()   # (catalog-relative path, sha256)

    @property
    def id(self) -> str:
        return self.data["id"]

    def __getitem__(self, key):
        return self.data[key]


@dataclass(frozen=True)
class Build:
    id: str
    frame: Part
    wheel: Part
    motor: Part
    driver: Part
    battery: Part
    ring: Part
    mount: str
    type: str
    spin: float   # default chassis spin, rad/s, counterclockwise positive
    root: str   # catalog directory that holds the mesh assets

    @property
    def parts(self) -> Dict[str, Part]:
        return {k: getattr(self, k) for k in KIND_DIRS}

    def estimates(self) -> List[str]:
        """Labels for every numeric group that has not been measured."""
        out = []
        for part in self.parts.values():
            prov = part["provenance"]
            for key in part.data:
                if key in COMMON and key not in ("mass_kg", "com_m", "inertia_kgm2"):
                    continue
                if key in ("mount", "interfaces", "shaft_interface", "mounts_supported"):
                    continue
                status = prov["fields"].get(key, prov["default"])
                if status != "measured":
                    out.append(f"{part.id}.{key} [{status}]")
        return out

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION, "id": self.id, "ring_mount": self.mount,
            "type": self.type, "spin_radps": self.spin,
            "parts": {k: thaw(p.data) for k, p in self.parts.items()},
            "assets": {k: dict(p.assets) for k, p in self.parts.items() if p.assets},
            "estimated": self.estimates(),
        }

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------- catalog

class Catalog:
    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root or DEFAULT_CATALOG).resolve()

    def builds(self) -> List[str]:
        return sorted(p.stem for p in (self.root / "builds").glob("*.yaml"))

    def _path(self, folder: str, ident: str, label: str) -> Path:
        if not isinstance(ident, str) or not _ID.match(ident):
            _fail(label, "id", f"invalid id {ident!r} (lowercase letters, digits, underscores)")
        return self.root / folder / f"{ident}.yaml"

    def load_build(self, ident: str) -> dict:
        raw = BUILD(_load_yaml(self._path("builds", ident, "build"), ident), ident, "")
        if raw["id"] != ident:
            _fail(ident, "id", f"does not match file name (found {raw['id']!r})")
        return raw

    def load_part(self, kind: str, ident: str) -> Part:
        raw = _load_yaml(self._path(KIND_DIRS[kind], ident, kind), ident)
        if isinstance(raw, Mapping) and raw.get("id") != ident:
            _fail(ident, "id", f"does not match file name (found {raw.get('id')!r})")
        return self.validate_part(kind, raw)

    def validate_part(self, kind: str, raw) -> Part:
        label = str(raw.get("id", kind)) if isinstance(raw, Mapping) else kind
        data = record({**COMMON, **SCHEMAS[kind]})(raw, label, "")
        if data["kind"] != kind:
            _fail(label, "kind", f"expected {kind!r}, got {data['kind']!r}")
        for key in data["provenance"]["fields"]:
            if key not in data:
                _fail(label, f"provenance.fields.{key}", "names a field this part does not have")
        if kind == "ring" and ("tube" in data) == ("meshes" in data):
            _fail(label, "tube/meshes", "give exactly one of tube or meshes")
        if kind == "ring" and "meshes" in data and "collision_glob" not in data["meshes"]:
            _fail(label, "meshes.collision_glob", "missing: a ring needs convex collision pieces")
        if kind == "frame" and "collision_glob" in data.get("meshes", {}):
            _fail(label, "meshes.collision_glob", "frames collide through geometry primitives")
        if kind == "wheel" and data["traction"]["mu_passive"] >= data["traction"]["mu_driven"]:
            _fail(label, "traction.mu_passive", "must be lower than mu_driven")
        assets = self._check_assets(label, data["meshes"]) if "meshes" in data else ()
        return Part(freeze(data), assets)

    def asset_path(self, rel: str, label="asset", field="path") -> Path:
        path = (self.root / rel).resolve()
        if Path(rel).is_absolute() or self.root not in path.parents:
            _fail(label, field, f"path escapes the catalog: {rel!r}")
        if not path.is_file():
            _fail(label, field, f"file not found: {rel!r}")
        return path

    def _check_assets(self, label, meshes):
        rels = [("meshes.visual", meshes["visual"])]
        glob = meshes.get("collision_glob")
        if glob:
            if Path(glob).is_absolute() or ".." in Path(glob).parts:
                _fail(label, "meshes.collision_glob", f"path escapes the catalog: {glob!r}")
            found = sorted(self.root.glob(glob))
            if not found:
                _fail(label, "meshes.collision_glob", f"no files match {glob!r}")
            rels += [("meshes.collision_glob", str(p.relative_to(self.root))) for p in found]
        hashes, clouds = [], {}
        for field, rel in rels:
            path = self.asset_path(rel, label, field)
            try:
                verts, faces = load_obj(path)
            except (ValueError, IndexError) as e:
                _fail(label, field, f"unreadable OBJ {rel!r}: {e}")
            if len(verts) < 4 or len(faces) < 4 or not np.isfinite(verts).all():
                _fail(label, field, f"degenerate or nonfinite mesh {rel!r}")
            clouds.setdefault(field, []).append(verts * UNIT_SCALE[meshes["units"]])
            hashes.append((rel, hashlib.sha256(path.read_bytes()).hexdigest()))
        for field, cloud in clouds.items():
            size = np.ptp(np.vstack(cloud), axis=0)
            if not np.allclose(size, meshes["bounds_m"], atol=1e-3):
                _fail(label, field, f"bounding size {np.round(size, 4).tolist()} m does not match "
                                    f"bounds_m {meshes['bounds_m']} (check units)")
        return tuple(hashes)

    def load_type(self, ident: str) -> dict:
        raw = TYPE(_load_yaml(self._path("types", ident, "type"), ident), ident, "")
        if raw["id"] != ident:
            _fail(ident, "id", f"does not match file name (found {raw['id']!r})")
        return raw

    def resolve(self, build, *, mount: Optional[str] = None, spin: Optional[float] = None) -> Build:
        """Resolve a build ID (or raw mapping) into an immutable Build.

        ``mount`` and ``spin`` override the build and show up in its ID.
        """
        raw = self.load_build(build) if isinstance(build, str) else BUILD(
            build, str(build.get("id", "build")), "")
        ident, ring_mount = raw["id"], raw["ring"]["mount"]
        if mount is not None and mount != ring_mount:
            ring_mount = choice(*MOUNTS)(mount, ident, "ring.mount")
            ident = f"{ident}+{mount}"
        rate = self.load_type(raw["type"])["spin_radps"]
        if spin is not None and spin != rate:
            rate = number()(spin, ident, "spin_radps")
            ident = f"{ident}+spin{rate:g}"
        parts = {
            "frame": self.load_part("frame", raw["frame"]),
            **{k: self.load_part(k, raw["drive"][k]) for k in ("wheel", "motor", "driver")},
            "battery": self.load_part("battery", raw["battery"]),
            "ring": self.load_part("ring", raw["ring"]["part"]),
        }
        return self._finish(ident, parts, ring_mount, raw["type"], rate)

    def _finish(self, ident, parts, ring_mount, type_, spin) -> Build:
        offered = {**parts["frame"]["interfaces"], "wheel": parts["motor"]["shaft_interface"]}
        for kind, interface in offered.items():
            got = parts[kind]["mount"]["interface"]
            if got != interface:
                _fail(parts[kind].id, "mount.interface",
                      f"{got!r} does not fit {interface!r} offered in build {ident}")
        if ring_mount not in parts["ring"]["mounts_supported"]:
            _fail(parts["ring"].id, "mounts_supported", f"does not support mount {ring_mount!r}")
        return Build(id=ident, mount=ring_mount, type=type_, spin=spin, root=str(self.root), **parts)

    def from_dict(self, d: dict) -> Build:
        """Rebuild a recorded Build, refusing it if its mesh files have changed."""
        parts = {k: self.validate_part(k, d["parts"][k]) for k in KIND_DIRS}
        for kind, hashes in d.get("assets", {}).items():
            if dict(parts[kind].assets) != hashes:
                _fail(parts[kind].id, "meshes", "asset files differ from the recorded hashes")
        return self._finish(d["id"], parts, d["ring_mount"], d["type"], number()(d["spin_radps"], d["id"], "spin_radps"))


def resolve(build, catalog: Optional[Path] = None, *, mount: Optional[str] = None,
            spin: Optional[float] = None) -> Build:
    return Catalog(catalog).resolve(build, mount=mount, spin=spin)
