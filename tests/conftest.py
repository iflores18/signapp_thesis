import pytest

from tests.notebook_helpers import load_pipeline, notebook_namespace


@pytest.fixture(scope="session")
def nb():
    """Section 2a's definitions from the notebook."""
    return notebook_namespace()


@pytest.fixture(scope="session")
def pipeline(nb):
    """extract_keypoints, normalize_sequence and to_nodes, as the notebook runs them."""
    return load_pipeline(nb)


@pytest.fixture
def chosen_depths(tmp_path, monkeypatch):
    """A chosen_depths.json with the Config default depth (N2-Ls1-Lt1) for every
    arm, used by main.py and benchmark.py instead of the repository's file.
    Returns (path, write) where write(arm_depths) rewrites it."""
    import json

    import benchmark
    import main as main_module
    import tuning

    path = tmp_path / "chosen_depths.json"

    def write(arm_depths=None):
        arms = {arm: {"n_blocks": 2, "L_spatial": 1, "L_temporal": 1} for arm in tuning.ARMS}
        arms.update(arm_depths or {})
        path.write_text(json.dumps({"format": tuning.CHOICE_FORMAT, "arms": arms}), encoding="utf-8")

    write()
    monkeypatch.setattr(main_module, "CHOSEN_DEPTHS", str(path))
    monkeypatch.setattr(benchmark, "CHOSEN_DEPTHS", str(path))
    return path, write
