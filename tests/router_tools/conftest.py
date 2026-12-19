from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def folded_case():
    @contextmanager
    def run(**label):
        with pytest.MonkeyPatch.context() as patch:
            try:
                yield patch
            except AssertionError as exc:
                raise AssertionError(f"{label}: {exc}") from exc

    return run


@pytest.fixture(params=[False, True], ids=["api-only", "native-augmented"])
def transport_contract_registry(request, tmp_path):
    base = Path(__file__).parent / "fixtures" / "registry.yaml"
    doc = yaml.safe_load(base.read_text())
    if request.param:
        doc["native_registry"] = {
            "schema_version": 1,
            "models": [
                {
                    "id": "native-sample",
                    "provider": "anthropic",
                    "model": "fixture-native",
                    "status": "active",
                    "execution_transport": "native",
                }
            ],
            "model_groups": {"native-only": ["native-sample"]},
        }
    target = tmp_path / base.name
    target.write_text(yaml.safe_dump(doc))
    return target
