"""Guards on data_pipeline.ipynb cells that the other tests do not execute."""

from tests.notebook_helpers import notebook_cell


def test_section_1_applies_rotation_metadata():
    """Phone clips carry a rotation note (445 clips at 180 degrees in
    videos_dataset). OpenCV ignores it unless CAP_PROP_ORIENTATION_AUTO is set,
    and MediaPipe then returns inverted skeletons without any error. Section 1
    must enable it on every capture before reading, and check that it took."""
    src = notebook_cell("cv2.VideoCapture")
    enable = src.index("cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)")
    assert src.index("cv2.VideoCapture(") < enable < src.index("cap.read()")
    assert "cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) != 1" in src
