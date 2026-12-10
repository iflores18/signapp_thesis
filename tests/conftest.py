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
