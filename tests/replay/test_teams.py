"""Team registry: model teams, provider liveries, fallbacks, and the web mirror."""

from __future__ import annotations

import json
import re
from pathlib import Path

from olympics.replay.teams import (
    BASELINE_TEAMS,
    MODEL_TEAMS,
    PROVIDER_IDS,
    PROVIDERS,
    ModelTeam,
    registry,
    team_for,
)

WEB_REGISTRY = Path(__file__).resolve().parents[2] / "web" / "src" / "teams" / "registry.ts"

EXPECTED_MODELS = {
    "gpt-6.1-sol_reasoning_high": ("GPT 6.1 Sol", "openai", "#2563eb"),
    "gpt-6-astra_reasoning_high": ("GPT 6 Astra", "openai", "#7c3aed"),
    "gemini-4-neon_reasoning_high": ("Gemini 4 Neon", "google", "#059669"),
    "gemini-4-carbon_reasoning_high": ("Gemini 4 Carbon", "google", "#db2777"),
}

_TS_TEAM = re.compile(r"M\('([^']+)', '([^']+)', '[^']*', '(\w+)', '(#[0-9a-fA-F]{6})'\)")
_TS_PROVIDER = re.compile(
    r"id: '(\w+)', name: '([^']+)', primary: '(#[0-9a-fA-F]{6})', "
    r"secondary: '(#[0-9a-fA-F]{6})', logo: (null|'[^']+'), wordmark: '([^']+)'"
)


def test_model_display_names_and_accents() -> None:
    got = {k: (t.display_name, t.provider, t.accent) for k, t in MODEL_TEAMS.items()}
    assert got == EXPECTED_MODELS


def test_providers_and_baselines() -> None:
    assert set(PROVIDERS) == set(PROVIDER_IDS) == {"openai", "google", "baseline"}
    for team in [*MODEL_TEAMS.values(), *BASELINE_TEAMS.values()]:
        assert team.provider in PROVIDERS
    assert set(BASELINE_TEAMS) == {"null", "naive", "reference"}
    assert {t.provider for t in BASELINE_TEAMS.values()} == {"baseline"}
    assert PROVIDERS["openai"].logo is None and PROVIDERS["openai"].wordmark == "OpenAI"
    assert PROVIDERS["google"].logo == "googlegemini"


def test_team_for_fallbacks() -> None:
    assert team_for("reference").provider == "baseline"
    assert team_for("gpt-7-nova").provider == "openai"
    assert team_for("gpt-7-nova").display_name == "gpt-7-nova"
    assert team_for("gemini-9-test").provider == "google"
    assert team_for("mystery").provider == "baseline"
    json.dumps(registry())


def test_web_registry_mirrors_python() -> None:
    ts = WEB_REGISTRY.read_text(encoding="utf-8")
    models_src, baselines_src = ts.split("export const BASELINES", 1)
    models_src = models_src.split("export const MODELS", 1)[1]
    web_models = {m[0]: ModelTeam(*m[1:]) for m in _TS_TEAM.findall(models_src)}
    web_baselines = {m[0]: ModelTeam(*m[1:]) for m in _TS_TEAM.findall(baselines_src)}
    assert web_models == MODEL_TEAMS
    assert web_baselines == BASELINE_TEAMS

    web_providers = {
        p[0]: (p[1], p[2], p[3], None if p[4] == "null" else p[4].strip("'"), p[5])
        for p in _TS_PROVIDER.findall(ts)
    }
    assert web_providers == {
        k: (v.name, v.primary, v.secondary, v.logo, v.wordmark) for k, v in PROVIDERS.items()
    }
