"""Standard verification suite for Olympic Pole Vault (`pole_vault`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.pole_vault.baselines.naive_policy import NaivePolicy
from olympics.events.pole_vault.baselines.null_policy import NullPolicy
from olympics.events.pole_vault.baselines.reference_policy import ReferencePolicy
from olympics.events.pole_vault.event import PoleVaultEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _DropPoleNoPlantPolicy(AthletePolicy):
    """Immediately releases the pole before planting to verify NO_PLANT_FOUL."""

    name = "drop_pole_no_plant"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.rel = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        act = self.h.stand_action.copy()
        act[self.rel] = 1.0
        return act


class _BarKnockFoulPolicy(ReferencePolicy):
    """Vaults without releasing the pole so the pole/athlete knocks the crossbar."""

    name = "bar_knock_foul"

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        act = super().act(obs)
        # Keep holding the pole through the crossbar plane to trigger BAR_KNOCKED_FOUL
        act[self.release_idx] = 0.0
        return act


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_pole_vault_determinism() -> None:
    r1 = run_attempt(PoleVaultEvent(), ReferencePolicy(), seed=0)
    r2 = run_attempt(PoleVaultEvent(), ReferencePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9
    assert r1.metrics["pole_planted"] is True
    assert r1.metrics["max_elastic_energy_j"] > 5.0


def test_pole_vault_three_tier_differentiation() -> None:
    null_res = evaluate_event("pole_vault", NullPolicy(), seeds=[0, 101])
    naive_res = evaluate_event("pole_vault", NaivePolicy(), seeds=[0, 101, 202, 303, 404])
    ref_res = evaluate_event("pole_vault", ReferencePolicy(), seeds=[0, 101, 202, 303, 404])

    assert null_res.valid_attempts == 0
    assert naive_res.valid_attempts >= 4
    assert ref_res.valid_attempts >= 4
    assert naive_res.best_raw_score >= 0.65
    assert ref_res.best_raw_score >= naive_res.best_raw_score * 1.25
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_pole_vault_foul_rules() -> None:
    # 1. NO_CROSSING_FOUL (and NO_PLANT_FOUL) from NullPolicy standing on runway
    r_null = run_attempt(PoleVaultEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert any(f.code == "NO_CROSSING_FOUL" for f in r_null.fouls)

    # 2. NO_PLANT_FOUL from dropping the pole immediately without planting
    r_no_plant = run_attempt(PoleVaultEvent(), _DropPoleNoPlantPolicy(), seed=0)
    assert not r_no_plant.valid
    assert any(f.code == "NO_PLANT_FOUL" for f in r_no_plant.fouls)

    # 3. BAR_KNOCKED_FOUL from vaulting into the crossbar without pole release
    r_knock = run_attempt(PoleVaultEvent(), _BarKnockFoulPolicy(), seed=0)
    assert not r_knock.valid
    assert any(f.code == "BAR_KNOCKED_FOUL" for f in r_knock.fouls)


def test_pole_vault_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "pole_vault",
        "olympics.events.pole_vault.baselines.reference_policy:ReferencePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score >= 0.90


def test_pole_vault_anti_cheat_nan_guard() -> None:
    r = run_attempt(PoleVaultEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_pole_vault_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(PoleVaultEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "pole_vault_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
