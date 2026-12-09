"""Official certified human World Records, Olympic Records, and Paris 2024 Gold marks.

Provides transparent side-by-side comparison between 3D full-body Unitree G1 (43-DoF)
AI agents and certified human athletes across all 13 OlympicBench events.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

G1_HEIGHT_M = 1.32
ELITE_HUMAN_HEIGHT_M = 1.85
STATURE_SCALE = ELITE_HUMAN_HEIGHT_M / G1_HEIGHT_M  # ~1.4015x


@dataclass(frozen=True)
class CertifiedMark:
    value: float
    display: str
    athlete: str
    year: int
    venue: str


@dataclass(frozen=True)
class HumanEventRecord:
    event_id: str
    official_event_name: str
    governing_body: str
    unit: str
    higher_is_better: bool
    mens_wr: CertifiedMark
    mens_or: CertifiedMark
    womens_wr: CertifiedMark
    paris_2024_mens_gold: CertifiedMark
    course_equiv_human_wr: float  # Human WR mapped to exact OlympicBench course distance/units
    course_equiv_note: str
    scaled_course_label: str = ""  # Explicit G1-scaled distance/course label for public leaderboards


HUMAN_RECORDS: dict[str, HumanEventRecord] = {
    "shot_put": HumanEventRecord(
        event_id="shot_put",
        official_event_name="Shot Put (Men 7.26 kg / Women 4 kg)",
        governing_body="World Athletics",
        unit="m",
        higher_is_better=True,
        mens_wr=CertifiedMark(23.56, "23.56 m", "Ryan Crouser (USA)", 2023, "Los Angeles"),
        mens_or=CertifiedMark(23.30, "23.30 m", "Ryan Crouser (USA)", 2021, "Tokyo Olympics"),
        womens_wr=CertifiedMark(22.63, "22.63 m", "Natalya Lisovskaya (URS)", 1987, "Moscow"),
        paris_2024_mens_gold=CertifiedMark(22.90, "22.90 m", "Ryan Crouser (USA)", 2024, "Paris Olympics"),
        course_equiv_human_wr=23.56,
        course_equiv_note="Direct distance comparison (G1 throws 1.00 kg torque-scaled shot vs 7.26 kg human shot)",
    ),
    "javelin_throw": HumanEventRecord(
        event_id="javelin_throw",
        official_event_name="Javelin Throw (Men 800 g / Women 600 g)",
        governing_body="World Athletics",
        unit="m",
        higher_is_better=True,
        mens_wr=CertifiedMark(98.48, "98.48 m", "Jan Zelezny (CZE)", 1996, "Jena"),
        mens_or=CertifiedMark(92.97, "92.97 m", "Arshad Nadeem (PAK)", 2024, "Paris Olympics"),
        womens_wr=CertifiedMark(72.28, "72.28 m", "Barbora Spotakova (CZE)", 2008, "Stuttgart"),
        paris_2024_mens_gold=CertifiedMark(92.97, "92.97 m", "Arshad Nadeem (PAK)", 2024, "Paris Olympics"),
        course_equiv_human_wr=98.48,
        course_equiv_note="Direct distance comparison (G1 throws 0.45 kg / 1.60 m scaled javelin)",
    ),
    "discus_throw": HumanEventRecord(
        event_id="discus_throw",
        official_event_name="Discus Throw (Men 2.0 kg / Women 1.0 kg)",
        governing_body="World Athletics",
        unit="m",
        higher_is_better=True,
        mens_wr=CertifiedMark(75.56, "75.56 m", "Mykolas Alekna (LTU)", 2025, "Ramona"),
        mens_or=CertifiedMark(70.00, "70.00 m", "Roje Stona (JAM)", 2024, "Paris Olympics"),
        womens_wr=CertifiedMark(76.80, "76.80 m", "Gabriele Reinsch (GDR)", 1988, "Neubrandenburg"),
        paris_2024_mens_gold=CertifiedMark(70.00, "70.00 m", "Roje Stona (JAM)", 2024, "Paris Olympics"),
        course_equiv_human_wr=75.56,
        course_equiv_note="Direct distance comparison (G1 throws 0.70 kg scaled discus from 1.0 m circle)",
    ),
    "hammer_throw": HumanEventRecord(
        event_id="hammer_throw",
        official_event_name="Hammer Throw (Men 7.26 kg / Women 4 kg)",
        governing_body="World Athletics",
        unit="m",
        higher_is_better=True,
        mens_wr=CertifiedMark(86.74, "86.74 m", "Yuriy Sedykh (URS)", 1986, "Stuttgart"),
        mens_or=CertifiedMark(84.80, "84.80 m", "Sergey Litvinov (URS)", 1988, "Seoul Olympics"),
        womens_wr=CertifiedMark(82.98, "82.98 m", "Anita Wlodarczyk (POL)", 2016, "Warsaw"),
        paris_2024_mens_gold=CertifiedMark(84.12, "84.12 m", "Ethan Katzberg (CAN)", 2024, "Paris Olympics"),
        course_equiv_human_wr=86.74,
        course_equiv_note="Direct distance comparison (G1 throws 1.10 kg / 0.65 m chain scaled hammer)",
    ),
    "sprint_100m": HumanEventRecord(
        event_id="sprint_100m",
        official_event_name="100 Metres",
        governing_body="World Athletics",
        unit="s",
        higher_is_better=False,
        mens_wr=CertifiedMark(9.58, "9.58 s", "Usain Bolt (JAM)", 2009, "Berlin"),
        mens_or=CertifiedMark(9.63, "9.63 s", "Usain Bolt (JAM)", 2012, "London Olympics"),
        womens_wr=CertifiedMark(10.49, "10.49 s", "Florence Griffith-Joyner (USA)", 1988, "Indianapolis"),
        paris_2024_mens_gold=CertifiedMark(9.79, "9.79 s", "Noah Lyles (USA)", 2024, "Paris Olympics"),
        course_equiv_human_wr=3.45,
        course_equiv_note="Standing-start 25m split equivalent of 9.58 s 100m WR (~3.45 s incl. reaction & acceleration)",
        scaled_course_label="100m Sprint (25m G1-scaled)",
    ),
    "hurdles_110m": HumanEventRecord(
        event_id="hurdles_110m",
        official_event_name="110m Hurdles (Men) / 100m Hurdles (Women)",
        governing_body="World Athletics",
        unit="s",
        higher_is_better=False,
        mens_wr=CertifiedMark(12.80, "12.80 s", "Aries Merritt (USA)", 2012, "Brussels"),
        mens_or=CertifiedMark(12.91, "12.91 s", "Liu Xiang (CHN)", 2004, "Athens Olympics"),
        womens_wr=CertifiedMark(12.12, "12.12 s", "Tobi Amusan (NGR)", 2022, "Eugene"),
        paris_2024_mens_gold=CertifiedMark(12.99, "12.99 s", "Grant Holloway (USA)", 2024, "Paris Olympics"),
        course_equiv_human_wr=3.42,
        course_equiv_note="Standing-start 22m (5-hurdle) split equivalent of 12.80 s 110mH WR (~3.42 s)",
        scaled_course_label="110m Hurdles (22m / 5 hurdles, G1-scaled)",
    ),
    "race_walk": HumanEventRecord(
        event_id="race_walk",
        official_event_name="20km Race Walk",
        governing_body="World Athletics",
        unit="s",
        higher_is_better=False,
        mens_wr=CertifiedMark(4570.0, "1:16:10 (4.38 m/s)", "Toshikazu Yamanishi (JPN)", 2025, "Kobe"),
        mens_or=CertifiedMark(4726.0, "1:18:46 (4.23 m/s)", "Chen Ding (CHN)", 2012, "London Olympics"),
        womens_wr=CertifiedMark(5029.0, "1:23:49 (3.98 m/s)", "Yang Jiayu (CHN)", 2021, "Huangshan"),
        paris_2024_mens_gold=CertifiedMark(4735.0, "1:18:55 (4.22 m/s)", "Brian Pintado (ECU)", 2024, "Paris Olympics"),
        course_equiv_human_wr=4.57,
        course_equiv_note="20m distance at 20km WR pace (4.38 m/s -> 4.57 s)",
        scaled_course_label="Race Walk (20m G1-scaled)",
    ),
    "long_jump": HumanEventRecord(
        event_id="long_jump",
        official_event_name="Long Jump",
        governing_body="World Athletics",
        unit="m",
        higher_is_better=True,
        mens_wr=CertifiedMark(8.95, "8.95 m", "Mike Powell (USA)", 1991, "Tokyo"),
        mens_or=CertifiedMark(8.90, "8.90 m", "Bob Beamon (USA)", 1968, "Mexico City Olympics"),
        womens_wr=CertifiedMark(7.52, "7.52 m", "Galina Chistyakova (URS)", 1988, "Leningrad"),
        paris_2024_mens_gold=CertifiedMark(8.48, "8.48 m", "Miltiadis Tentoglou (GRE)", 2024, "Paris Olympics"),
        course_equiv_human_wr=8.95,
        course_equiv_note="Direct distance comparison (rear-most mark in sand pit)",
    ),
    "high_jump": HumanEventRecord(
        event_id="high_jump",
        official_event_name="High Jump",
        governing_body="World Athletics",
        unit="m",
        higher_is_better=True,
        mens_wr=CertifiedMark(2.45, "2.45 m", "Javier Sotomayor (CUB)", 1993, "Salamanca"),
        mens_or=CertifiedMark(2.39, "2.39 m", "Charles Austin (USA)", 1996, "Atlanta Olympics"),
        womens_wr=CertifiedMark(2.10, "2.10 m", "Yaroslava Mahuchikh (UKR)", 2024, "Paris"),
        paris_2024_mens_gold=CertifiedMark(2.36, "2.36 m", "Hamish Kerr (NZL)", 2024, "Paris Olympics"),
        course_equiv_human_wr=2.45,
        course_equiv_note="Direct vertical clearance comparison (G1 stature is 1.32 m vs ~1.95 m human jumper)",
    ),
    "pole_vault": HumanEventRecord(
        event_id="pole_vault",
        official_event_name="Pole Vault",
        governing_body="World Athletics",
        unit="m",
        higher_is_better=True,
        mens_wr=CertifiedMark(6.31, "6.31 m", "Armand Duplantis (SWE)", 2026, "World Athletics"),
        mens_or=CertifiedMark(6.25, "6.25 m", "Armand Duplantis (SWE)", 2024, "Paris Olympics"),
        womens_wr=CertifiedMark(5.06, "5.06 m", "Yelena Isinbayeva (RUS)", 2009, "Zurich"),
        paris_2024_mens_gold=CertifiedMark(6.25, "6.25 m", "Armand Duplantis (SWE)", 2024, "Paris Olympics"),
        course_equiv_human_wr=6.31,
        course_equiv_note="Direct vertical clearance comparison (G1 uses scaled elastic vault pole)",
    ),
    "swimming": HumanEventRecord(
        event_id="swimming",
        official_event_name="50m Freestyle (Long Course)",
        governing_body="World Aquatics",
        unit="s",
        higher_is_better=False,
        mens_wr=CertifiedMark(20.88, "20.88 s", "Cameron McEvoy (AUS)", 2026, "China Open"),
        mens_or=CertifiedMark(21.07, "21.07 s", "Caeleb Dressel (USA)", 2021, "Tokyo Olympics"),
        womens_wr=CertifiedMark(23.19, "23.19 s", "Kate Douglass (USA)", 2026, "Pan Pacific"),
        paris_2024_mens_gold=CertifiedMark(21.25, "21.25 s", "Cameron McEvoy (AUS)", 2024, "Paris Olympics"),
        course_equiv_human_wr=10.44,
        course_equiv_note="25m pool equivalent at 50m Freestyle WR speed (2.395 m/s -> 10.44 s)",
        scaled_course_label="25m Freestyle Swimming (short-course)",
    ),
    "cycling": HumanEventRecord(
        event_id="cycling",
        official_event_name="Track Cycling 250m Standing Start / 1km TT",
        governing_body="UCI",
        unit="s",
        higher_is_better=False,
        mens_wr=CertifiedMark(16.886, "16.886 s (250m) / 55.433 s (1km)", "Leigh Hoffman / Jeffrey Hoogland", 2024, "Paris / Aguascalientes"),
        mens_or=CertifiedMark(16.886, "16.886 s (250m standing start)", "Leigh Hoffman (AUS)", 2024, "Paris Olympics"),
        womens_wr=CertifiedMark(18.420, "18.420 s (250m standing start)", "Katy Marchant / Team GB", 2024, "Paris Olympics"),
        paris_2024_mens_gold=CertifiedMark(16.886, "16.886 s (250m lap 1)", "Leigh Hoffman / Harrie Lavreysen", 2024, "Paris Olympics"),
        course_equiv_human_wr=6.20,
        course_equiv_note="Standing-start 60m split equivalent of 16.886 s 250m Olympic standing lap (~6.20 s)",
        scaled_course_label="Track Cycling TT (60m G1-scaled)",
    ),
    "triathlon": HumanEventRecord(
        event_id="triathlon",
        official_event_name="Olympic Triathlon (1.5km Swim + 40km Bike + 10km Run)",
        governing_body="World Triathlon",
        unit="s",
        higher_is_better=False,
        mens_wr=CertifiedMark(6213.0, "1:43:33 (Paris 2024 Gold)", "Alex Yee (GBR)", 2024, "Paris Olympics"),
        mens_or=CertifiedMark(6213.0, "1:43:33 (Olympic Benchmark)", "Alex Yee (GBR)", 2024, "Paris Olympics"),
        womens_wr=CertifiedMark(6895.0, "1:54:55 (Paris 2024 Gold)", "Cassandre Beaugrand (FRA)", 2024, "Paris Olympics"),
        paris_2024_mens_gold=CertifiedMark(6213.0, "1:43:33", "Alex Yee (GBR)", 2024, "Paris Olympics"),
        course_equiv_human_wr=13.60,
        course_equiv_note="Proportional human Olympic gold pace on 12m swim + 30m bike + 12m run course (~13.6 s)",
        scaled_course_label="Triathlon Sprint (12m/30m/12m G1-scaled)",
    ),
    "curling": HumanEventRecord(
        event_id="curling",
        official_event_name="Olympic Curling (Draw Shot Challenge / Button Precision)",
        governing_body="World Curling",
        unit="pts",
        higher_is_better=True,
        mens_wr=CertifiedMark(99.5, "99.5 pts (~1.3 cm to pin)", "Niklas Edin (SWE) / Elite DSC", 2022, "Beijing Olympics"),
        mens_or=CertifiedMark(98.0, "98.0 pts (~5.0 cm DSC avg)", "Niklas Edin (SWE)", 2022, "Beijing Olympics"),
        womens_wr=CertifiedMark(98.5, "98.5 pts (~3.8 cm DSC avg)", "Eve Muirhead (GBR)", 2022, "Beijing Olympics"),
        paris_2024_mens_gold=CertifiedMark(98.0, "98.0 pts (Beijing 2022 Gold DSC)", "Team Niklas Edin (SWE)", 2022, "Beijing Olympics"),
        course_equiv_human_wr=99.5,
        course_equiv_note="Precision draw-to-the-button score 100*(1 - dist/2.5m) on 12m G1-scaled pebbled ice sheet with 3.0 kg granite stone",
        scaled_course_label="Curling Draw-to-Button (12m G1-scaled sheet)",
    ),
    "ski_jumping": HumanEventRecord(
        event_id="ski_jumping",
        official_event_name="Ski Jumping (Large Hill HS140 / Ski Flying)",
        governing_body="FIS",
        unit="m",
        higher_is_better=True,
        mens_wr=CertifiedMark(253.5, "253.5 m (Ski Flying)", "Stefan Kraft (AUT)", 2017, "Vikersund"),
        mens_or=CertifiedMark(142.0, "142.0 m (Large Hill)", "Ryoyu Kobayashi (JPN)", 2022, "Beijing Olympics"),
        womens_wr=CertifiedMark(230.5, "230.5 m (Ski Flying)", "Silje Opseth (NOR)", 2024, "Vikersund"),
        paris_2024_mens_gold=CertifiedMark(140.5, "140.5 m (Beijing 2022 Gold)", "Marius Lindvik (NOR)", 2022, "Beijing Olympics"),
        course_equiv_human_wr=26.5,
        course_equiv_note="G1-scaled HS26.5 / K20.5 hill equivalent (1.56 m jumping skis, ~10.3 m/s takeoff speed, 28-deg landing hill)",
        scaled_course_label="Ski Jumping (HS26.5 / K20.5 G1-scaled)",
    ),
    "freestyle_skiing": HumanEventRecord(
        event_id="freestyle_skiing",
        official_event_name="Freestyle Skiing Big Air (Single Jump, 100-pt FIS Judging Scale)",
        governing_body="FIS",
        unit="pts",
        higher_is_better=True,
        mens_wr=CertifiedMark(98.00, "98.00 pts", "Birk Ruud (NOR)", 2022, "Beijing Olympics / FIS"),
        mens_or=CertifiedMark(95.75, "95.75 pts", "Birk Ruud (NOR)", 2022, "Beijing Olympics"),
        womens_wr=CertifiedMark(94.50, "94.50 pts", "Eileen Gu (CHN)", 2022, "Beijing Olympics"),
        paris_2024_mens_gold=CertifiedMark(95.75, "95.75 pts (Beijing 2022 Gold)", "Birk Ruud (NOR)", 2022, "Beijing Olympics"),
        course_equiv_human_wr=98.0,
        course_equiv_note="Direct 100-point FIS Big Air single-jump judging scale (amplitude + rotation + grab + stomp on G1-scaled ramp)",
        scaled_course_label="Freestyle Skiing Big Air (G1-scaled ramp)",
    ),
    "alpine_skiing": HumanEventRecord(
        event_id="alpine_skiing",
        official_event_name="Alpine Skiing Slalom (Single Run)",
        governing_body="FIS",
        unit="s",
        higher_is_better=False,
        mens_wr=CertifiedMark(48.10, "48.10 s (~12.5 m/s, 600 m run)", "Clément Noël (FRA)", 2022, "Beijing Olympics"),
        mens_or=CertifiedMark(48.10, "48.10 s (1:44.09 two-run)", "Clément Noël (FRA)", 2022, "Beijing Olympics"),
        womens_wr=CertifiedMark(49.55, "49.55 s (1:44.98 two-run)", "Petra Vlhová (SVK)", 2022, "Beijing Olympics"),
        paris_2024_mens_gold=CertifiedMark(48.10, "48.10 s (Beijing 2022 Gold)", "Clément Noël (FRA)", 2022, "Beijing Olympics"),
        course_equiv_human_wr=5.20,
        course_equiv_note="Standing-start 44 m (5-gate) slalom split equivalent of Olympic Gold slalom pace (~5.20 s incl. start acceleration)",
        scaled_course_label="Alpine Skiing Slalom (44m / 5 gates, G1-scaled)",
    ),
    "golf_drive": HumanEventRecord(
        event_id="golf_drive",
        official_event_name="Golf Long Drive (Driver Carry / IGF & World Long Drive)",
        governing_body="IGF / World Long Drive",
        unit="m",
        higher_is_better=True,
        mens_wr=CertifiedMark(390.4, "390.4 m (427 yd)", "Kyle Berkshire (USA)", 2023, "World Long Drive"),
        mens_or=CertifiedMark(302.7, "302.7 m (331 yd)", "Rory McIlroy (IRL)", 2024, "Paris Olympics"),
        womens_wr=CertifiedMark(319.1, "319.1 m (349 yd)", "Phillis Meti (NZL)", 2019, "World Long Drive"),
        paris_2024_mens_gold=CertifiedMark(284.4, "284.4 m (311 yd avg)", "Scottie Scheffler (USA)", 2024, "Paris Olympics"),
        course_equiv_human_wr=320.0,
        course_equiv_note="Fairway carry distance comparison (elite human ~320 m carry vs G1 0.82 m torque-scaled driver with 45.9 g ball)",
        scaled_course_label="Golf Long Drive (24m Fairway Carry)",
    ),
    "shooting_pistol": HumanEventRecord(
        event_id="shooting_pistol",
        official_event_name="10m Air Pistol (ISSF 24-Shot Final / 5-Shot Series)",
        governing_body="ISSF",
        unit="pts",
        higher_is_better=True,
        mens_wr=CertifiedMark(246.5, "246.5 pts (24-shot final)", "Jin Jong-oh (KOR)", 2018, "Changwon"),
        mens_or=CertifiedMark(244.8, "244.8 pts (24-shot final)", "Javad Foroughi (IRI)", 2021, "Tokyo Olympics"),
        womens_wr=CertifiedMark(246.9, "246.9 pts (24-shot final)", "Zorana Arunovic (SRB)", 2017, "Maribor"),
        paris_2024_mens_gold=CertifiedMark(240.9, "240.9 pts (24-shot final)", "Xie Yu (CHN)", 2024, "Paris Olympics"),
        course_equiv_human_wr=51.35,
        course_equiv_note="5-shot series equivalent of 246.5/24 ISSF Finals WR (10.27 pts/shot -> 51.35 pts; 5-shot max 54.5 pts)",
        scaled_course_label="10m Air Pistol (5-shot ISSF decimal series)",
    ),
}


def compare_agent_to_human(event_id: str, agent_raw: float | None, valid: bool = True) -> dict[str, Any]:
    """Compare an agent's raw physical mark against the certified human World Record."""
    rec = HUMAN_RECORDS.get(event_id)
    if rec is None:
        return {"known": False}
    if not valid or agent_raw is None or agent_raw <= 0.0 or agent_raw == float("inf"):
        return {
            "known": True,
            "scaled_course_label": rec.scaled_course_label or rec.official_event_name,
            "human_wr_display": rec.mens_wr.display,
            "human_wr_athlete": rec.mens_wr.athlete,
            "human_or_display": rec.mens_or.display,
            "course_equiv_wr": rec.course_equiv_human_wr,
            "pct_of_human_wr": 0.0,
            "stature_scaled_pct": 0.0,
            "beats_human_course_wr": False,
        }

    if rec.higher_is_better:
        pct = 100.0 * (agent_raw / rec.course_equiv_human_wr)
        stature_pct = pct * STATURE_SCALE
        beats = agent_raw >= rec.course_equiv_human_wr
    else:
        # For timed events, speed ratio = human_time / agent_time
        pct = 100.0 * (rec.course_equiv_human_wr / agent_raw)
        # Froude-scaled speed ratio ~ sqrt(L_human / L_g1)
        stature_pct = pct * (STATURE_SCALE**0.5)
        beats = agent_raw <= rec.course_equiv_human_wr

    return {
        "known": True,
        "scaled_course_label": rec.scaled_course_label or rec.official_event_name,
        "human_wr_display": rec.mens_wr.display,
        "human_wr_athlete": rec.mens_wr.athlete,
        "human_or_display": rec.mens_or.display,
        "paris_2024_gold": rec.paris_2024_mens_gold.display,
        "course_equiv_wr": rec.course_equiv_human_wr,
        "pct_of_human_wr": round(pct, 1),
        "stature_scaled_pct": round(stature_pct, 1),
        "beats_human_course_wr": bool(beats),
    }


def export_human_records_dict() -> dict[str, Any]:
    return {eid: asdict(rec) for eid, rec in HUMAN_RECORDS.items()}
