import hashlib
import json
import sys
import types
from pathlib import Path

import pytest
from robosuite.utils import mjmodel_cache

XML = "<mujoco model='x'><worldbody><geom type='sphere' size='0.1'/></worldbody></mujoco>"


class FakeModel:
    nq = 1
    nv = 2
    nu = 3
    nbody = 4
    ngeom = 5


class FakeEntry:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _patch_compile(monkeypatch, calls):
    def fake_compile(xml):
        calls.append(xml)
        return FakeModel()

    monkeypatch.setattr(mjmodel_cache.mujoco.MjModel, "from_xml_string", fake_compile)


def _manifest(tmp_path: Path, *, cache_key: str, xml_sha256: str) -> Path:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "strict_xml_sha256": True,
                "entries": {
                    cache_key: {
                        "cache_key": cache_key,
                        "xml_sha256": xml_sha256,
                        "shm_name": "/fake",
                        "region_size": 100,
                        "buffer_size": 80,
                        "mj_version": 30801,
                        "nq": 1,
                        "nv": 2,
                        "nu": 3,
                        "nbody": 4,
                        "ngeom": 5,
                        "model_xml": "/tmp/model.xml",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return manifest_path


def _patch_rtxbridge(monkeypatch, calls):
    def attach_copy(entry):
        calls.append(entry)
        return FakeModel()

    monkeypatch.setitem(
        sys.modules,
        "rtxbridge_mjmodel",
        types.SimpleNamespace(ShmMjModelEntry=FakeEntry, attach_copy=attach_copy),
    )


def test_off_mode_compiles_normally(monkeypatch):
    compile_calls = []
    _patch_compile(monkeypatch, compile_calls)
    provider = mjmodel_cache.MjModelCacheProvider(mode="off")

    decision = provider.get_model(xml=XML, cache_key="suite:task")

    assert decision.model.__class__ is FakeModel
    assert decision.enabled is False
    assert decision.hit is False
    assert decision.fallback_compile is True
    assert compile_calls == [XML]


def test_probe_mode_writes_final_xml_then_compiles(monkeypatch, tmp_path):
    compile_calls = []
    _patch_compile(monkeypatch, compile_calls)
    provider = mjmodel_cache.MjModelCacheProvider(mode="probe", probe_dir=str(tmp_path))

    decision = provider.get_model(xml=XML, cache_key="suite:task/name")

    assert decision.miss_reason == "probe_mode"
    assert compile_calls == [XML]
    xml_files = list(tmp_path.glob("*.xml"))
    json_files = list(tmp_path.glob("*.json"))
    assert len(xml_files) == 1
    assert len(json_files) == 1
    assert xml_files[0].read_text(encoding="utf-8") == XML
    sidecar = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert sidecar["cache_key"] == "suite:task/name"
    assert sidecar["xml_sha256"] == hashlib.sha256(XML.encode("utf-8")).hexdigest()


def test_fallback_mode_attaches_on_hash_match(monkeypatch, tmp_path):
    compile_calls = []
    attach_calls = []
    _patch_compile(monkeypatch, compile_calls)
    _patch_rtxbridge(monkeypatch, attach_calls)
    cache_key = "suite:task"
    manifest_path = _manifest(
        tmp_path,
        cache_key=cache_key,
        xml_sha256=hashlib.sha256(XML.encode("utf-8")).hexdigest(),
    )
    provider = mjmodel_cache.MjModelCacheProvider(mode="fallback", manifest_path=str(manifest_path))

    decision = provider.get_model(xml=XML, cache_key=cache_key)

    assert decision.hit is True
    assert decision.fallback_compile is False
    assert compile_calls == []
    assert len(attach_calls) == 1
    assert attach_calls[0].cache_key == cache_key


def test_fallback_mode_compiles_on_miss(monkeypatch, tmp_path):
    compile_calls = []
    attach_calls = []
    _patch_compile(monkeypatch, compile_calls)
    _patch_rtxbridge(monkeypatch, attach_calls)
    manifest_path = _manifest(tmp_path, cache_key="suite:other", xml_sha256="0" * 64)
    provider = mjmodel_cache.MjModelCacheProvider(mode="fallback", manifest_path=str(manifest_path))

    decision = provider.get_model(xml=XML, cache_key="suite:task")

    assert decision.hit is False
    assert decision.fallback_compile is True
    assert decision.miss_reason == "missing_cache_key"
    assert compile_calls == [XML]
    assert attach_calls == []


def test_require_mode_raises_on_miss(tmp_path):
    manifest_path = _manifest(tmp_path, cache_key="suite:other", xml_sha256="0" * 64)
    provider = mjmodel_cache.MjModelCacheProvider(mode="require", manifest_path=str(manifest_path))

    with pytest.raises(RuntimeError, match="missing_cache_key"):
        provider.get_model(xml=XML, cache_key="suite:task")


@pytest.mark.parametrize(
    ("mode", "raises"),
    [
        ("fallback", False),
        ("require", True),
    ],
)
def test_hash_mismatch_fallback_or_raise(monkeypatch, tmp_path, mode, raises):
    compile_calls = []
    _patch_compile(monkeypatch, compile_calls)
    cache_key = "suite:task"
    manifest_path = _manifest(tmp_path, cache_key=cache_key, xml_sha256="0" * 64)
    provider = mjmodel_cache.MjModelCacheProvider(mode=mode, manifest_path=str(manifest_path))

    if raises:
        with pytest.raises(RuntimeError, match="xml_sha256_mismatch"):
            provider.get_model(xml=XML, cache_key=cache_key)
        assert compile_calls == []
    else:
        decision = provider.get_model(xml=XML, cache_key=cache_key)
        assert decision.miss_reason == "xml_sha256_mismatch"
        assert decision.fallback_compile is True
        assert compile_calls == [XML]
