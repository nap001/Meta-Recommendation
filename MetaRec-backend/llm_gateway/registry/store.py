"""In-memory ProviderRegistry store and default registrations (v1)."""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

from llm_gateway.constants import (
    AdapterKind,
    CredentialStatus,
    DEFAULT_CURRENCY,
    DEFAULT_MODEL_CONTEXT_WINDOW,
    DEFAULT_MODEL_MAX_OUTPUT_TOKENS,
    DEFAULT_PRICE_TABLE_VERSION,
    DEFAULT_PRICING_SNAPSHOT_ID,
    ProviderId,
)
from llm_gateway.registry.models import (
    ModelLimitV1,
    ParameterRulesV1,
    ProviderCapabilityV1,
    ProviderFeaturesV1,
)
from llm_gateway.registry.pricing import ModelPriceV1, PricingSnapshotV1

logger = logging.getLogger(__name__)


class ProviderRegistry:
    """In-memory store of ProviderCapabilityV1 and PricingSnapshotV1 configurations."""

    def __init__(self) -> None:
        self._providers: Dict[str, ProviderCapabilityV1] = {}
        self._pricing_snapshots: Dict[str, PricingSnapshotV1] = {}
        self._register_defaults()

    def register_provider(self, capability: ProviderCapabilityV1) -> None:
        self._providers[capability.provider_id] = capability

    def get_provider(self, provider_id: str) -> Optional[ProviderCapabilityV1]:
        return self._providers.get(provider_id)

    def list_providers(self) -> List[ProviderCapabilityV1]:
        return list(self._providers.values())

    def register_pricing_snapshot(self, snapshot: PricingSnapshotV1) -> None:
        self._pricing_snapshots[snapshot.pricing_snapshot_id] = snapshot

    def get_pricing_snapshot(self, snapshot_id: str) -> PricingSnapshotV1:
        if snapshot_id in self._pricing_snapshots:
            return self._pricing_snapshots[snapshot_id]
        # Return default zero-price snapshot if not found
        return PricingSnapshotV1(pricing_snapshot_id=snapshot_id)

    def _register_defaults(self) -> None:
        # 1. Deterministic Fake Provider
        fake_cap = ProviderCapabilityV1(
            provider_id=ProviderId.FAKE.value,
            adapter_kind=AdapterKind.FAKE.value,
            enabled=True,
            credential_status=CredentialStatus.READY.value,
            models=[
                ModelLimitV1(model_id="fake-fast", context_window=DEFAULT_MODEL_CONTEXT_WINDOW, max_output_tokens=DEFAULT_MODEL_MAX_OUTPUT_TOKENS),
                ModelLimitV1(model_id="fake-strong", context_window=DEFAULT_MODEL_CONTEXT_WINDOW, max_output_tokens=8192),
                ModelLimitV1(model_id="fake-reasoning", context_window=DEFAULT_MODEL_CONTEXT_WINDOW, max_output_tokens=8192, is_reasoning_model=True),
            ],
            features=ProviderFeaturesV1(
                supports_sync=True,
                supports_async=True,
                supports_streaming=True,
                supports_json_object=True,
                supports_json_schema=True,
                supports_tools=True,
                supports_forced_tool_choice=True,
                supports_seed=True,
                supports_provider_usage=True,
            ),
        )
        self.register_provider(fake_cap)

        # 2. Groq Provider (OpenAI-compatible)
        groq_cap = ProviderCapabilityV1(
            provider_id=ProviderId.GROQ.value,
            adapter_kind=AdapterKind.OPENAI_COMPATIBLE.value,
            enabled=True,
            credential_status=CredentialStatus.READY.value if os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY") else CredentialStatus.MISSING.value,
            models=[
                ModelLimitV1(model_id="openai/gpt-oss-120b", context_window=131072, max_output_tokens=65536),
                ModelLimitV1(model_id="openai/gpt-oss-20b", context_window=131072, max_output_tokens=65536),
                ModelLimitV1(model_id="qwen/qwen3.8-27b", context_window=131072, max_output_tokens=16384),
                ModelLimitV1(model_id="allam-2-7b", context_window=4096, max_output_tokens=4096),
            ],
            features=ProviderFeaturesV1(
                supports_sync=True,
                supports_async=True,
                supports_streaming=True,
                supports_json_object=True,
                supports_json_schema=False,
                supports_tools=True,
                supports_forced_tool_choice=True,
                supports_seed=True,
                supports_provider_usage=True,
            ),
        )
        self.register_provider(groq_cap)

        # 3. Azure OpenAI Provider (Active GA models as of Dec 2026)
        azure_cap = ProviderCapabilityV1(
            provider_id=ProviderId.AZURE_OPENAI.value,
            adapter_kind=AdapterKind.AZURE_OPENAI.value,
            enabled=True,
            credential_status=CredentialStatus.READY.value if os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") else CredentialStatus.MISSING.value,
            models=[
                ModelLimitV1(model_id="gpt-6.2-sol", context_window=1050000, max_output_tokens=128000, is_reasoning_model=True),
                ModelLimitV1(model_id="gpt-6.1-terra", context_window=1050000, max_output_tokens=128000, is_reasoning_model=True),
                ModelLimitV1(model_id="gpt-6-luna", context_window=1050000, max_output_tokens=128000, is_reasoning_model=True),
                ModelLimitV1(model_id="gpt-5.4-mini", context_window=400000, max_output_tokens=128000, is_reasoning_model=True),
            ],
            parameter_rules=ParameterRulesV1(
                forbidden_parameters=["seed"]
            ),
        )
        self.register_provider(azure_cap)

        # 4. OpenAI Direct Provider (Active non-deprecated models verified via /v1/models, shutdown_date=None)
        openai_cap = ProviderCapabilityV1(
            provider_id=ProviderId.OPENAI.value,
            adapter_kind=AdapterKind.OPENAI_COMPATIBLE.value,
            enabled=True,
            credential_status=CredentialStatus.READY.value if os.getenv("OPENAI_API_KEY") else CredentialStatus.MISSING.value,
            models=[
                ModelLimitV1(model_id="gpt-6.2-sol", context_window=1050000, max_output_tokens=128000, is_reasoning_model=True),
                ModelLimitV1(model_id="gpt-6.1-terra", context_window=1050000, max_output_tokens=128000, is_reasoning_model=True),
                ModelLimitV1(model_id="gpt-6-luna", context_window=1050000, max_output_tokens=128000, is_reasoning_model=True),
                ModelLimitV1(model_id="gpt-5.4-mini", context_window=400000, max_output_tokens=128000, is_reasoning_model=True),
            ],
            features=ProviderFeaturesV1(
                supports_sync=True,
                supports_async=True,
                supports_streaming=True,
                supports_json_object=True,
                supports_json_schema=True,
                supports_tools=True,
                supports_forced_tool_choice=True,
                supports_seed=True,
                supports_provider_usage=True,
            ),
        )
        self.register_provider(openai_cap)

        # 5. OpenAI Base HTTP Provider
        openai_base_cap = ProviderCapabilityV1(
            provider_id=ProviderId.OPENAI_BASE.value,
            adapter_kind=AdapterKind.OPENAI_BASE.value,
            enabled=True,
            credential_status=CredentialStatus.READY.value if os.getenv("OPENAI_API_KEY") else CredentialStatus.MISSING.value,
            models=[
                ModelLimitV1(model_id="gpt-6.2-sol", context_window=1050000, max_output_tokens=128000, is_reasoning_model=True),
                ModelLimitV1(model_id="gpt-6.1-terra", context_window=1050000, max_output_tokens=128000, is_reasoning_model=True),
                ModelLimitV1(model_id="gpt-6-luna", context_window=1050000, max_output_tokens=128000, is_reasoning_model=True),
                ModelLimitV1(model_id="gpt-5.4-mini", context_window=400000, max_output_tokens=128000, is_reasoning_model=True),
            ],
            features=ProviderFeaturesV1(
                supports_sync=True,
                supports_async=True,
                supports_streaming=True,
                supports_json_object=True,
                supports_json_schema=True,
                supports_tools=True,
                supports_forced_tool_choice=True,
                supports_seed=True,
                supports_provider_usage=True,
            ),
            price_table_version=DEFAULT_PRICE_TABLE_VERSION,
            data_policy_ref="openai_standard_terms",
        )
        self.register_provider(openai_base_cap)

        # 6. Anthropic Claude Provider (Active Claude 5.5 production models as of Dec 2026)
        anthropic_cap = ProviderCapabilityV1(
            provider_id=ProviderId.ANTHROPIC.value,
            adapter_kind=AdapterKind.ANTHROPIC.value,
            enabled=True,
            credential_status=CredentialStatus.READY.value if os.getenv("ANTHROPIC_API_KEY") else CredentialStatus.MISSING.value,
            models=[
                ModelLimitV1(model_id="claude-opus-5-5", context_window=1000000, max_output_tokens=128000),
                ModelLimitV1(model_id="claude-sonnet-5-5", context_window=1000000, max_output_tokens=128000),
                ModelLimitV1(model_id="claude-haiku-5-5", context_window=1000000, max_output_tokens=128000),
            ],
            features=ProviderFeaturesV1(
                supports_sync=True,
                supports_async=True,
                supports_streaming=True,
                supports_json_object=True,
                supports_json_schema=False,
                supports_tools=True,
                supports_forced_tool_choice=True,
                supports_seed=False,
                supports_provider_usage=True,
            ),
            parameter_rules=ParameterRulesV1(
                forbidden_parameters=["seed"]
            ),
            price_table_version=DEFAULT_PRICE_TABLE_VERSION,
            data_policy_ref="anthropic_standard_terms",
        )
        self.register_provider(anthropic_cap)

        # 7. Google Gemini Provider (OpenAI-compatible endpoint; active models verified via /v1beta/openai/models)
        gemini_cap = ProviderCapabilityV1(
            provider_id=ProviderId.GEMINI.value,
            adapter_kind=AdapterKind.OPENAI_COMPATIBLE.value,
            enabled=True,
            credential_status=(
                CredentialStatus.READY.value
                if (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
                else CredentialStatus.MISSING.value
            ),
            models=[
                ModelLimitV1(model_id="gemini-4-hydrogen", context_window=1048576, max_output_tokens=65536),
                ModelLimitV1(model_id="gemini-3.8-flash", context_window=1048576, max_output_tokens=65536),
                ModelLimitV1(model_id="gemini-3.5-flash-lite", context_window=1048576, max_output_tokens=65536),
                ModelLimitV1(model_id="gemini-3.1-flash-lite", context_window=1048576, max_output_tokens=65536),
            ],
            features=ProviderFeaturesV1(
                supports_sync=True,
                supports_async=True,
                supports_streaming=True,
                supports_json_object=True,
                supports_json_schema=True,
                supports_tools=True,
                supports_forced_tool_choice=True,
                supports_seed=False,
                supports_provider_usage=True,
            ),
            parameter_rules=ParameterRulesV1(
                forbidden_parameters=["seed"]
            ),
            price_table_version=DEFAULT_PRICE_TABLE_VERSION,
            data_policy_ref="google_gemini_api_terms",
        )
        self.register_provider(gemini_cap)

        # 8. Standard Pricing Snapshot (Verified Dec 2026 short-context standard rates per 1M tokens)
        default_pricing = PricingSnapshotV1(
            pricing_snapshot_id=DEFAULT_PRICING_SNAPSHOT_ID,
            currency=DEFAULT_CURRENCY,
            effective_time_utc=0.0,
            rates={
                "fake_provider:fake-fast": ModelPriceV1(input_price_per_1m=0.10, output_price_per_1m=0.20),
                "fake_provider:fake-strong": ModelPriceV1(input_price_per_1m=2.50, output_price_per_1m=10.00),
                "fake_provider:fake-reasoning": ModelPriceV1(input_price_per_1m=3.00, output_price_per_1m=12.00),
                "groq:openai/gpt-oss-120b": ModelPriceV1(input_price_per_1m=0.33, output_price_per_1m=0.71),
                "groq:openai/gpt-oss-20b": ModelPriceV1(input_price_per_1m=0.17, output_price_per_1m=0.36),
                "groq:qwen/qwen3.8-27b": ModelPriceV1(input_price_per_1m=0.80, output_price_per_1m=4.00),
                "groq:allam-2-7b": ModelPriceV1(input_price_per_1m=0.10, output_price_per_1m=0.10),
                "azure_openai:gpt-6.2-sol": ModelPriceV1(input_price_per_1m=2.00, output_price_per_1m=10.00),
                "azure_openai:gpt-6.1-terra": ModelPriceV1(input_price_per_1m=1.00, output_price_per_1m=5.00),
                "azure_openai:gpt-6-luna": ModelPriceV1(input_price_per_1m=0.10, output_price_per_1m=0.50),
                "azure_openai:gpt-5.4-mini": ModelPriceV1(input_price_per_1m=0.75, output_price_per_1m=4.50),
                "openai:gpt-6.2-sol": ModelPriceV1(input_price_per_1m=2.00, output_price_per_1m=10.00),
                "openai:gpt-6.1-terra": ModelPriceV1(input_price_per_1m=1.00, output_price_per_1m=5.00),
                "openai:gpt-6-luna": ModelPriceV1(input_price_per_1m=0.10, output_price_per_1m=0.50),
                "openai:gpt-5.4-mini": ModelPriceV1(input_price_per_1m=0.75, output_price_per_1m=4.50),
                "openai_base:gpt-6.2-sol": ModelPriceV1(input_price_per_1m=2.00, output_price_per_1m=10.00),
                "openai_base:gpt-6.1-terra": ModelPriceV1(input_price_per_1m=1.00, output_price_per_1m=5.00),
                "openai_base:gpt-6-luna": ModelPriceV1(input_price_per_1m=0.10, output_price_per_1m=0.50),
                "openai_base:gpt-5.4-mini": ModelPriceV1(input_price_per_1m=0.75, output_price_per_1m=4.50),
                "anthropic:claude-opus-5-5": ModelPriceV1(input_price_per_1m=4.00, output_price_per_1m=20.00),
                "anthropic:claude-sonnet-5-5": ModelPriceV1(input_price_per_1m=2.00, output_price_per_1m=10.00),
                "anthropic:claude-haiku-5-5": ModelPriceV1(input_price_per_1m=0.10, output_price_per_1m=0.50),
                "gemini:gemini-4-hydrogen": ModelPriceV1(input_price_per_1m=1.50, output_price_per_1m=7.50),
                "gemini:gemini-3.8-flash": ModelPriceV1(input_price_per_1m=0.75, output_price_per_1m=3.75),
                "gemini:gemini-3.5-flash-lite": ModelPriceV1(input_price_per_1m=0.30, output_price_per_1m=2.50),
                "gemini:gemini-3.1-flash-lite": ModelPriceV1(input_price_per_1m=0.25, output_price_per_1m=1.50),
            },
        )
        self.register_pricing_snapshot(default_pricing)


_GLOBAL_REGISTRY: Optional[ProviderRegistry] = None


def get_provider_registry() -> ProviderRegistry:
    """Return the global ProviderRegistry singleton, initializing defaults if needed."""
    global _GLOBAL_REGISTRY
    if _GLOBAL_REGISTRY is None:
        _GLOBAL_REGISTRY = ProviderRegistry()
    return _GLOBAL_REGISTRY
