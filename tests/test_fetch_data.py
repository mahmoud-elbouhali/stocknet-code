import shutil
import zipfile

import pytest

from scripts.fetch_data import fetch_dataset, fetch_glove


@pytest.fixture
def fixture_glove_zip(tmp_path):
    zip_path = tmp_path / "glove.twitter.27B.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("glove.twitter.27B.50d.txt", "the 0.1 0.2 0.3\n")
        zf.writestr("glove.twitter.27B.100d.txt", "the 0.1 0.2 0.3 0.4 0.5 0.6\n")
    return str(zip_path)


def test_fetch_dataset_invokes_git_clone_with_expected_url(tmp_path):
    calls = []
    fetch_dataset(str(tmp_path), git_clone=lambda *a, **k: calls.append((a, k)))
    assert "stocknet-dataset" in str(calls[0])


def test_fetch_glove_extracts_only_requested_dimension(tmp_path, fixture_glove_zip):
    fetch_glove(str(tmp_path), dim=50, downloader=lambda url, path: shutil.copy(fixture_glove_zip, path))
    assert (tmp_path / "glove.twitter.27B.50d.txt").exists()
    assert not (tmp_path / "glove.twitter.27B.100d.txt").exists()
