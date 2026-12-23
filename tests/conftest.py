import shutil

import pytest

from arcbots_sim.assembly import Instance
from arcbots_sim.catalog import DEFAULT_CATALOG, Catalog, resolve
from arcbots_sim.runtime import Simulation


@pytest.fixture
def make_sim():
    def make(a="prototype_a", b=None, spin=0.0, **kwargs):
        """Not spinning unless asked, so each effect can be tested alone."""
        robots = [Instance("A", resolve(a, spin=spin) if isinstance(a, str) else a)]
        if b:
            robots.append(Instance("B", resolve(b, spin=spin) if isinstance(b, str) else b))
        return Simulation(robots, **kwargs)
    return make


@pytest.fixture
def catalog(tmp_path):
    """A writable copy of the shipped catalog."""
    root = tmp_path / "catalog"
    shutil.copytree(DEFAULT_CATALOG, root)
    return Catalog(root)


@pytest.fixture
def edit(catalog):
    def edit(rel, old, new):
        path = catalog.root / rel
        text = path.read_text()
        assert old in text
        path.write_text(text.replace(old, new, 1))
    return edit
