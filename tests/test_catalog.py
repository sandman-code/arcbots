import pytest

from arcbots_sim.catalog import CatalogError, resolve

WHEEL, MOTOR = "wheels/omni_38_v1.yaml", "motors/coliao_6v_1000_est_v1.yaml"
FRAME, RING = "frames/circular_v1.yaml", "rings/tri_arc_v1.yaml"
CAD, BUILD = "rings/tri_arc_cad_v1.yaml", "builds/prototype_a.yaml"


@pytest.mark.parametrize("rel, old, new, expected", [
    (WHEEL, "mass_kg: 0.025", "mass_kg: .nan", r"omni_38_v1: mass_kg: must be finite"),
    (WHEEL, "mass_kg: 0.025", "mass_kg: -1.0", r"omni_38_v1: mass_kg: must be > 0"),
    (WHEEL, "mass_kg: 0.025\n", "", r"omni_38_v1: mass_kg: missing"),
    (WHEEL, "radius_m: 0.019", "radius_m: 0.0", r"omni_38_v1: radius_m: must be > 0"),
    (WHEEL, "radius_m: 0.019", "radius_m: 0.019\ncolour: red", r"omni_38_v1: colour: unknown field"),
    (WHEEL, "mu_passive: 0.08", "mu_passive: 0.9", r"omni_38_v1: traction.mu_passive"),
    (WHEEL, "interface: d_shaft_6mm_v1", "interface: hex_v1", r"omni_38_v1: mount.interface: 'hex_v1' does not fit"),
    (MOTOR, "stall_torque_nm: 0.03\n", "", r"coliao\w+: stall_torque_nm: missing \(a missing value is not zero\)"),
    (MOTOR, "rotor_inertia_kgm2: 1.0e-5", "rotor_inertia_kgm2: 1e-5", r"write exponents as 1.0e-5"),
    (MOTOR, "no_load_rpm: user_reported", "nonsense: measured", r"provenance.fields.nonsense"),
    (FRAME, "izz: 7.623e-4", "izz: 9.0e-3", r"circular_v1: inertia_kgm2: impossible inertia"),
    (FRAME, "izz: 7.623e-4", "izz: -7.0e-4", r"circular_v1: inertia_kgm2: impossible inertia"),
    (RING, "revision: 1", "revision: 1\nrevision: 2", r"tri_arc_v1: document: duplicate key"),
    (CAD, "units: mm", "units: in", r"tri_arc_cad_v1: meshes.visual: bounding size"),
    (CAD, "visual: assets/tri_arc/visual.obj", "visual: ../../pyproject.toml", r"meshes.visual: path escapes the catalog"),
    (CAD, "visual: assets/tri_arc/visual.obj", "visual: assets/none.obj", r"meshes.visual: file not found"),
    (BUILD, "mount: fixed", "mount: glued", r"prototype_a: ring.mount: expected one of"),
    (BUILD, "wheel: omni_38_v1", "wheel: ../wheels/omni_38_v1", r"invalid id"),
    (BUILD, "type: attack", "type: wizard", r"wizard: id: no such catalog entry"),
    (BUILD, "wheel: omni_38_v1", "wheel: no_such_wheel", r"no_such_wheel: id: no such catalog entry"),
])
def test_bad_data_names_part_and_field(catalog, edit, rel, old, new, expected):
    edit(rel, old, new)
    build = {CAD: "cad_example", MOTOR: "prototype_b"}.get(rel, "prototype_a")
    with pytest.raises(CatalogError, match=expected):
        catalog.resolve(build)


def test_all_shipped_builds_resolve(catalog):
    assert {"prototype_a", "prototype_b", "alternate", "cad_example"} <= set(catalog.builds())
    for name in catalog.builds():
        assert resolve(name).id == name


def test_prototypes_differ_only_in_motor_mount_and_type():
    a, b = resolve("prototype_a"), resolve("prototype_b")
    assert (a.mount, b.mount) == ("fixed", "passive") and a.spin > b.spin > 0
    assert all(a.parts[k].data == b.parts[k].data for k in a.parts if k != "motor")


def test_alternate_changes_every_swappable_part():
    a, b = resolve("prototype_a"), resolve("alternate")
    assert all(a.parts[k].id != b.parts[k].id for k in ("frame", "wheel", "motor", "ring"))


def test_every_build_spins_by_type(catalog, edit):
    assert all(catalog.resolve(b).spin != 0 for b in catalog.builds())
    edit("types/attack.yaml", "spin_radps: 30.0", "spin_radps: -9.0")
    assert catalog.resolve("prototype_a").spin == -9.0
    assert catalog.resolve("prototype_a", spin=5.0).id == "prototype_a+spin5"
    edit("types/attack.yaml", "spin_radps: -9.0", "")
    with pytest.raises(CatalogError, match="attack: spin_radps: missing"):
        catalog.resolve("prototype_a")


def test_builds_are_immutable():
    build = resolve("prototype_a")
    with pytest.raises(TypeError):
        build.wheel.data["mass_kg"] = 1.0
    with pytest.raises(TypeError):
        build.wheel["traction"]["mu_driven"] = 1.0


def test_provenance_labels():
    labels = resolve("prototype_b").estimates()
    assert "coliao_6v_1000_est_v1.no_load_rpm [user_reported]" in labels
    assert "coliao_6v_1000_est_v1.stall_torque_nm [synthetic]" in labels


def test_round_trip_and_changed_asset(catalog):
    build = catalog.resolve("cad_example")
    assert catalog.from_dict(build.to_dict()).digest == build.digest
    piece = next((catalog.root / "assets/tri_arc").glob("collision_*.obj"))
    piece.write_text(piece.read_text() + "# touched\n")
    with pytest.raises(CatalogError, match="differ from the recorded hashes"):
        catalog.from_dict(build.to_dict())
