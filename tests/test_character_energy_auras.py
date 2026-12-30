import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gil_replay.boundaries import BoundaryEvent
from gil_replay.catalog import CardCatalog
from gil_replay.character_tracking import CharacterFact, CharacterStateTracker
from gil_replay.character_vision import (
    local_energy_facts,
    opponent_energy_facts,
    positive_aura_facts,
)
from gil_replay.ledger import verify_bundle
from gil_replay.recorder import MatchRecorder

FIXTURES = Path(__file__).parent / "fixtures" / "video_actions"


class CharacterEnergyAuraTests(unittest.TestCase):
    def test_reviewed_energy_pips_active_and_standby(self):
        frame = np.asarray(Image.open(FIXTURES / "5-85.png").convert("RGB"))
        self.assertEqual(set(local_energy_facts(frame, 0, (7, 10, 10), (2, 2, 2))), {
            CharacterFact("player", 0, "energy", 0, 2),
            CharacterFact("player", 1, "energy", 1, 2),
            CharacterFact("player", 2, "energy", 0, 2),
        })
        self.assertEqual(local_energy_facts(frame, 0, (7, 10, 10), (None, None, None)), ())
        self.assertEqual(local_energy_facts(frame, 0, (7, 10, 0), (None, 2, 2)), (
            CharacterFact("player", 1, "energy", 1, 2),
        ))
        masked = frame.copy()
        masked[221:230, 411:420] = 0
        self.assertEqual(local_energy_facts(masked, 0, (7, 10, 10), (None, 2, None)), ())

    def test_reviewed_opponent_active_and_standby_energy(self):
        for name, hp, active, expected in (
            ("5-85", (9, 10, 10), 2, (0, 0, 1)),
            ("5-40", (10, 10, 10), 0, (0, 0, 0)),
        ):
            with self.subTest(name=name):
                frame = np.asarray(Image.open(FIXTURES / f"{name}.png").convert("RGB"))
                row = (
                    *(CharacterFact("opponent", i, "hp", value) for i, value in enumerate(hp)),
                    CharacterFact("opponent", active, "active", 1),
                )
                capacities = (3, 3, 2)
                self.assertEqual(opponent_energy_facts(frame, row, capacities), tuple(
                    CharacterFact("opponent", i, "energy", value, capacities[i])
                    for i, value in enumerate(expected)
                ))
                self.assertEqual(opponent_energy_facts(frame, row, (None, None, None)), ())
                self.assertEqual(opponent_energy_facts(frame, row[:-1], capacities), ())
                self.assertEqual(opponent_energy_facts(np.zeros_like(frame), row, capacities), ())
                masked = frame.copy()
                y = 69 if active == 0 else 53
                masked[y-4:y+5, 334:343] = 100
                self.assertFalse(any(
                    fact.slot == 0 for fact in opponent_energy_facts(masked, row, capacities)
                ))

    def test_ambiguous_pip_does_not_become_zero(self):
        frame = np.asarray(Image.open(FIXTURES / "5-85.png").convert("RGB"))
        with patch("gil_replay.character_vision.read_energy", return_value={"energy": None}):
            self.assertEqual(local_energy_facts(frame, 0, (7, 10, 10), (2, 2, 2)), ())
        self.assertEqual(local_energy_facts(np.zeros_like(frame), 0, (7, 10, 10), (2, 2, 2)), ())

    def test_reviewed_positive_aura_icons_both_sides(self):
        frame = np.asarray(Image.open(FIXTURES / "5-85.png").convert("RGB"))
        own = (
            CharacterFact("player", 0, "hp", 7),
            CharacterFact("player", 0, "active", 1),
        )
        enemy = (
            CharacterFact("opponent", 0, "hp", 9),
            CharacterFact("opponent", 2, "active", 1),
        )
        self.assertEqual(positive_aura_facts(frame, "player", own), (
            CharacterFact("player", 0, "aura", "pyro"),
        ))
        self.assertEqual(positive_aura_facts(frame, "opponent", enemy), (
            CharacterFact("opponent", 0, "aura", "electro"),
        ))
        self.assertEqual(positive_aura_facts(frame, "opponent", enemy[:1]), ())
        self.assertEqual(positive_aura_facts(np.zeros_like(frame), "player", own), ())

    def test_temporal_capacity_change_and_invalid_aura(self):
        tracker = CharacterStateTracker(750)
        a = CharacterFact("player", 0, "energy", 1, 2)
        b = CharacterFact("player", 0, "energy", 1, 3)
        invalid = CharacterFact("player", 0, "aura", "unknown")
        tracker.push(0, (a, invalid))
        self.assertEqual(tracker.push(250, (b, invalid)), ())
        self.assertEqual(tracker.push(500, (b, invalid)), (b,))
        self.assertEqual(tracker.push(750, (CharacterFact("player", 0, "energy", 4, 2),)), ())

    def test_catalog_capacity_and_positive_aura_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog = CardCatalog({
                "source": {"kind": "synthetic"},
                "cards": [],
                "characters": [
                    {"id": "known", "names": {"en": "Known"}, "max_energy": 2},
                    {"id": "other", "names": {"en": "Other"}, "max_energy": 3},
                ],
            }, root / "catalog.json")
            recorder = MatchRecorder(
                output_directory=root, journal_path=root / "journal.jsonl",
                session_id="test", match_number=1, observer_id="us", opponent_id="them",
                source="synthetic", fps=4, catalog=catalog,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            self.assertEqual(recorder.character_energy_capacities(), (None, None, None))
            recorder._append(
                at_ms=0, kind="character_identified", actor="us",
                payload={"slot": 1, "character_id": "known", "name_en": "Known"},
            )
            self.assertEqual(recorder.character_energy_capacities(), (None, 2, None))
            recorder._append(
                at_ms=0, kind="character_identified", actor="them",
                payload={"slot": 2, "character_id": "other", "name_en": "Other"},
            )
            self.assertEqual(recorder.character_energy_capacities("opponent"), (None, None, 3))
            enemy_energy = CharacterFact("opponent", 2, "energy", 2, 3)
            enemy_wrong = CharacterFact("opponent", 0, "energy", 1, 2)
            energy = CharacterFact("player", 1, "energy", 1, 2)
            wrong = CharacterFact("player", 0, "energy", 1, 2)
            aura = CharacterFact("opponent", 1, "aura", "hydro")
            facts = (energy, wrong, aura, enemy_energy, enemy_wrong)
            recorder.record_character_state(0, facts)
            recorder.record_character_state(250, facts)
            recorder.record_character_state(500, facts)
            recorder.record_character_state(750, ())
            recorder.record_character_state(1000, facts)
            recorder.record_character_state(1250, facts)
            state = recorder.writer.state["players"]
            self.assertEqual(state["us"]["characters"]["us.character_2"]["energy"], 1)
            self.assertIsNone(state["us"]["characters"]["us.character_1"]["energy"])
            self.assertEqual(state["them"]["characters"]["them.character_3"]["energy"], 2)
            self.assertIsNone(state["them"]["characters"]["them.character_1"]["energy"])
            self.assertIsNone(state["them"]["characters"]["them.character_2"]["auras"])
            unresolved = [
                event for event in recorder.writer.events
                if event["kind"] == "observation_unresolved"
            ]
            self.assertEqual(len(unresolved), 1)
            self.assertEqual(unresolved[0]["payload"]["scope"], "positive_only")
            self.assertEqual(unresolved[0]["payload"]["observed_element"], "hydro")
            self.assertTrue(unresolved[0]["evidence"])
            self.assertFalse(any(event["kind"] == "auras_set" for event in recorder.writer.events))
            self.assertTrue(verify_bundle(recorder.writer.bundle(), catalog=catalog)["valid"])


    def test_aura_positive_evidence_is_deduplicated_until_confirmed_defeat(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = MatchRecorder(
                output_directory=root, journal_path=root / "journal.jsonl",
                session_id="test", match_number=1, observer_id="us", opponent_id="them",
                source="synthetic", fps=4,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            hydro = CharacterFact("opponent", 1, "aura", "hydro")
            cryo = CharacterFact("opponent", 1, "aura", "cryo")
            dead = CharacterFact("opponent", 1, "hp", 0)
            alive = CharacterFact("opponent", 1, "hp", 5)
            for at_ms, fact in (
                (0, hydro), (500, cryo), (1000, hydro),
                (1500, dead), (2000, alive), (2500, hydro),
            ):
                recorder.record_character_state(at_ms, (fact,))
                recorder.record_character_state(at_ms + 250, (fact,))
            events = recorder.writer.events
            unresolved = [e for e in events if e["kind"] == "observation_unresolved"]
            self.assertEqual([e["payload"]["observed_element"] for e in unresolved],
                             ["hydro", "cryo", "hydro"])
            self.assertFalse(any(e["kind"] == "auras_set" for e in events))
            state = recorder.writer.state["players"]["them"]["characters"]["them.character_2"]
            self.assertIsNone(state["auras"])
            self.assertTrue(verify_bundle(recorder.writer.bundle())["valid"])
