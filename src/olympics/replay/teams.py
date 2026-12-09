"""Team registry for replay headers: model id -> display name + provider livery.

``logo`` is a simple-icons slug, or ``None`` when the provider shows a typographic
``wordmark`` badge instead (simple-icons has no OpenAI mark). The web registry
(``web/src/teams/``) mirrors these ids.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

PROVIDER_IDS = ("openai", "google", "baseline")


@dataclass(frozen=True)
class Provider:
    id: str
    name: str
    primary: str
    secondary: str
    logo: str | None
    wordmark: str


@dataclass(frozen=True)
class ModelTeam:
    display_name: str
    provider: str
    accent: str


PROVIDERS: dict[str, Provider] = {
    "openai": Provider("openai", "OpenAI", "#0d0d0d", "#ffffff", None, "OpenAI"),
    "google": Provider("google", "Google Gemini", "#8e75b2", "#4285f4", "googlegemini", "Gemini"),
    "baseline": Provider("baseline", "Baseline", "#9ca3af", "#374151", None, "REF"),
}

MODEL_TEAMS: dict[str, ModelTeam] = {
    "gpt-6.1-sol_reasoning_high": ModelTeam("GPT 6.1 Sol", "openai", "#2563eb"),
    "gpt-6-astra_reasoning_high": ModelTeam("GPT 6 Astra", "openai", "#7c3aed"),
    "gemini-4-neon_reasoning_high": ModelTeam("Gemini 4 Neon", "google", "#059669"),
    "gemini-4-carbon_reasoning_high": ModelTeam("Gemini 4 Carbon", "google", "#db2777"),
}

BASELINE_TEAMS: dict[str, ModelTeam] = {
    "null": ModelTeam("Null", "baseline", "#6b7280"),
    "naive": ModelTeam("Naive", "baseline", "#9ca3af"),
    "reference": ModelTeam("Reference", "baseline", "#e5e7eb"),
}

_PREFIX_PROVIDERS = (
    ("gpt", "openai"),
    ("gemini", "google"),
)


def team_for(agent_id: str) -> ModelTeam:
    """Team for a model/baseline id; unknown ids keep their id as name and a guessed provider."""
    if agent_id in MODEL_TEAMS:
        return MODEL_TEAMS[agent_id]
    if agent_id in BASELINE_TEAMS:
        return BASELINE_TEAMS[agent_id]
    provider = next(
        (p for prefix, p in _PREFIX_PROVIDERS if agent_id.lower().startswith(prefix)), "baseline"
    )
    return ModelTeam(agent_id, provider, PROVIDERS[provider].primary)


def registry() -> dict[str, object]:
    """JSON-ready registry (providers + models + baselines) for tooling and the web app."""
    return {
        "providers": {k: asdict(v) for k, v in PROVIDERS.items()},
        "models": {k: asdict(v) for k, v in MODEL_TEAMS.items()},
        "baselines": {k: asdict(v) for k, v in BASELINE_TEAMS.items()},
    }
