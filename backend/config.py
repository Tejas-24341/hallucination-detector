"""Pipeline configuration (env defaults + optional per-request overrides)."""

from __future__ import annotations



import os

from dataclasses import asdict, dataclass

from typing import Any, Dict, Optional





def _env_bool(name: str, default: bool = False) -> bool:

    raw = os.getenv(name, "true" if default else "false")

    return raw.lower() in ("true", "1", "yes")





def _env_float(name: str, default: Optional[float]) -> Optional[float]:

    raw = os.getenv(name, "")

    if raw == "" or raw.lower() == "none":

        return default

    try:

        return float(raw)

    except ValueError:

        return default





@dataclass

class PipelineConfig:

    nli_pooling: str = "top1"

    risk_mode: str = "v2"

    verify_requires_grounded: bool = False

    keep_short_factual: bool = False

    nli_temperature: Optional[float] = 1.0

    nli_tau_entail: Optional[float] = None

    nli_tau_contradict: Optional[float] = None



    @classmethod

    def from_env(cls) -> "PipelineConfig":

        return cls(

            nli_pooling=os.getenv("NLI_POOLING", "top1"),

            risk_mode=os.getenv("RISK_MODE", "v2"),

            verify_requires_grounded=_env_bool("VERIFY_REQUIRES_GROUNDED", False),

            keep_short_factual=_env_bool("KEEP_SHORT_FACTUAL", False),

            nli_temperature=_env_float("NLI_TEMPERATURE", 1.0),

            nli_tau_entail=_env_float("NLI_TAU_ENTAIL", None),

            nli_tau_contradict=_env_float("NLI_TAU_CONTRADICT", None),

        )



    def merge_override(self, override: Optional[Dict[str, Any]]) -> "PipelineConfig":

        if not override:

            return self

        data = asdict(self)

        for key, value in override.items():

            if value is not None and key in data:

                data[key] = value

        return PipelineConfig(**data)



    def classify_kwargs(self) -> Dict[str, Any]:

        kw: Dict[str, Any] = {}

        if self.nli_temperature is not None:

            kw["temperature"] = self.nli_temperature

        if self.nli_tau_entail is not None or self.nli_tau_contradict is not None:
            kw["tau_entail"] = self.nli_tau_entail
            kw["tau_contradict"] = self.nli_tau_contradict

        return kw



    def to_public_dict(self) -> Dict[str, Any]:

        return asdict(self)
