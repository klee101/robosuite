from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco

_DEFAULT_PROVIDER = None
_DEFAULT_PROVIDER_ENV = None
_VALID_MODES = {"off", "probe", "fallback", "require"}


@dataclass
class MjModelCacheDecision:
    model: Any
    enabled: bool
    mode: str
    cache_key: str | None
    xml_sha256: str
    hit: bool
    fallback_compile: bool
    miss_reason: str | None
    attach_copy_s: float
    compile_s: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("model", None)
        return payload


class MjModelCacheProvider:
    def __init__(
        self,
        *,
        mode: str = "off",
        manifest_path: str | None = None,
        strict_xml_sha256: bool = True,
        probe_dir: str | None = None,
    ):
        mode = mode.lower()
        if mode not in _VALID_MODES:
            raise ValueError(f"Unsupported MuJoCo model cache mode: {mode}")
        self.mode = mode
        self.manifest_path = manifest_path
        self.strict_xml_sha256 = strict_xml_sha256
        self.probe_dir = Path(probe_dir) if probe_dir else None
        self.manifest = self._load_manifest(manifest_path)
        if self.manifest.get("strict_xml_sha256") is False and strict_xml_sha256:
            self.strict_xml_sha256 = True

    @classmethod
    def from_env(cls) -> "MjModelCacheProvider":
        strict = _env_bool("ROBOSUITE_MJMODEL_CACHE_STRICT_XML_SHA256", default=True)
        return cls(
            mode=os.environ.get("ROBOSUITE_MJMODEL_CACHE_MODE", "off"),
            manifest_path=os.environ.get("ROBOSUITE_MJMODEL_CACHE_MANIFEST"),
            strict_xml_sha256=strict,
            probe_dir=os.environ.get("ROBOSUITE_MJMODEL_CACHE_PROBE_DIR"),
        )

    def get_model(self, *, xml: str, cache_key: str | None) -> MjModelCacheDecision:
        xml_sha256 = self._hash_xml(xml)

        if self.mode == "off":
            return self._compile_decision(
                xml=xml,
                enabled=False,
                cache_key=cache_key,
                xml_sha256=xml_sha256,
                miss_reason=None,
            )

        if self.mode == "probe":
            model, compile_s = self._compile_model(xml)
            self._write_probe(cache_key=cache_key, xml=xml, xml_sha256=xml_sha256, model=model)
            return MjModelCacheDecision(
                model=model,
                enabled=True,
                mode=self.mode,
                cache_key=cache_key,
                xml_sha256=xml_sha256,
                hit=False,
                fallback_compile=True,
                miss_reason="probe_mode",
                attach_copy_s=0.0,
                compile_s=compile_s,
            )

        entry_data = self._lookup_entry(cache_key)
        if entry_data is None:
            return self._miss_or_raise(
                xml=xml,
                cache_key=cache_key,
                xml_sha256=xml_sha256,
                miss_reason="missing_cache_key",
            )

        manifest_sha256 = entry_data.get("xml_sha256")
        if self.strict_xml_sha256 and manifest_sha256 != xml_sha256:
            return self._miss_or_raise(
                xml=xml,
                cache_key=cache_key,
                xml_sha256=xml_sha256,
                miss_reason="xml_sha256_mismatch",
            )

        try:
            attach_start = time.perf_counter()
            model = self._attach_copy_model(entry_data)
            attach_copy_s = time.perf_counter() - attach_start
        except Exception as exc:
            return self._miss_or_raise(
                xml=xml,
                cache_key=cache_key,
                xml_sha256=xml_sha256,
                miss_reason=f"attach_copy_failed:{exc}",
            )

        return MjModelCacheDecision(
            model=model,
            enabled=True,
            mode=self.mode,
            cache_key=cache_key,
            xml_sha256=xml_sha256,
            hit=True,
            fallback_compile=False,
            miss_reason=None,
            attach_copy_s=attach_copy_s,
            compile_s=0.0,
        )

    def _hash_xml(self, xml: str) -> str:
        return hashlib.sha256(xml.encode("utf-8")).hexdigest()

    def _lookup_entry(self, cache_key: str | None) -> dict[str, Any] | None:
        if not cache_key:
            return None
        entries = self.manifest.get("entries")
        if not isinstance(entries, dict):
            return None
        entry = entries.get(cache_key)
        return entry if isinstance(entry, dict) else None

    def _miss_or_raise(
        self,
        *,
        xml: str,
        cache_key: str | None,
        xml_sha256: str,
        miss_reason: str,
    ) -> MjModelCacheDecision:
        if self.mode == "require":
            raise RuntimeError(
                f"Required MuJoCo model cache miss for key {cache_key!r}: {miss_reason}; "
                f"manifest={self.manifest_path!r}"
            )
        return self._compile_decision(
            xml=xml,
            enabled=True,
            cache_key=cache_key,
            xml_sha256=xml_sha256,
            miss_reason=miss_reason,
        )

    def _compile_decision(
        self,
        *,
        xml: str,
        enabled: bool,
        cache_key: str | None,
        xml_sha256: str,
        miss_reason: str | None,
    ) -> MjModelCacheDecision:
        model, compile_s = self._compile_model(xml)
        return MjModelCacheDecision(
            model=model,
            enabled=enabled,
            mode=self.mode,
            cache_key=cache_key,
            xml_sha256=xml_sha256,
            hit=False,
            fallback_compile=True,
            miss_reason=miss_reason,
            attach_copy_s=0.0,
            compile_s=compile_s,
        )

    def _compile_model(self, xml: str) -> tuple[Any, float]:
        compile_start = time.perf_counter()
        model = mujoco.MjModel.from_xml_string(xml)
        return model, time.perf_counter() - compile_start

    def _attach_copy_model(self, entry_data: dict[str, Any]) -> Any:
        from rtxbridge_mjmodel import ShmMjModelEntry, attach_copy

        entry = ShmMjModelEntry(**entry_data)
        return attach_copy(entry)

    def _write_probe(self, *, cache_key: str | None, xml: str, xml_sha256: str, model: Any) -> None:
        if self.probe_dir is None:
            return
        self.probe_dir.mkdir(parents=True, exist_ok=True)
        stem = _safe_probe_stem(cache_key or xml_sha256)
        xml_path = self.probe_dir / f"{stem}.xml"
        json_path = self.probe_dir / f"{stem}.json"
        xml_path.write_text(xml, encoding="utf-8")
        json_path.write_text(
            json.dumps(
                {
                    "cache_key": cache_key,
                    "xml_sha256": xml_sha256,
                    "nq": getattr(model, "nq", None),
                    "nv": getattr(model, "nv", None),
                    "nu": getattr(model, "nu", None),
                    "nbody": getattr(model, "nbody", None),
                    "ngeom": getattr(model, "ngeom", None),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _load_manifest(manifest_path: str | None) -> dict[str, Any]:
        if not manifest_path:
            return {}
        path = Path(manifest_path)
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)


def get_default_mjmodel_cache_provider() -> MjModelCacheProvider:
    global _DEFAULT_PROVIDER, _DEFAULT_PROVIDER_ENV
    env_key = (
        os.environ.get("ROBOSUITE_MJMODEL_CACHE_MODE", "off"),
        os.environ.get("ROBOSUITE_MJMODEL_CACHE_MANIFEST"),
        os.environ.get("ROBOSUITE_MJMODEL_CACHE_STRICT_XML_SHA256"),
        os.environ.get("ROBOSUITE_MJMODEL_CACHE_PROBE_DIR"),
    )
    if _DEFAULT_PROVIDER is None or _DEFAULT_PROVIDER_ENV != env_key:
        _DEFAULT_PROVIDER = MjModelCacheProvider.from_env()
        _DEFAULT_PROVIDER_ENV = env_key
    return _DEFAULT_PROVIDER


def _env_bool(name: str, *, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _safe_probe_stem(value: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return stem[:180] or "mjmodel_probe"
