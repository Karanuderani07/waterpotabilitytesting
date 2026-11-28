import pytest

from potability.synthetic import make_synthetic
from potability.train import main as train_main


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    train_main(["--synthetic", "--quick", "--out", str(d), "--reports", str(d / "reports")])
    return d


@pytest.fixture(scope="session")
def df():
    return make_synthetic(600)
