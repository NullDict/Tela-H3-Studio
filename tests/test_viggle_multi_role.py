# -*- coding: utf-8 -*-
"""Tests for Viggle Remake multi-character references and role-1 binding."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import studio.app as studio_app
from studio import schemas
from studio.services import comfy_llm, generation_runner
from tests.test_v049_audit_fixes import (
    _dummy_cfg,
    _dummy_doc,
    _write_dit_safetensors,
    _write_dummy_safetensors,
    _write_text_encoder,
)


class LlmJsonParsingTests(unittest.TestCase):
    def test_parse_llm_json_handles_fences_raw_newlines_smart_quotes_and_trailing_commas(self) -> None:
        raw = '```json\n{"role_desc": "a "quoted" line\nnext", "char_type": "realistic",}\n```'
        obj = comfy_llm._parse_llm_json(raw)
        self.assertEqual(obj["char_type"], "realistic")
        self.assertIn("quoted", obj["role_desc"])
        self.assertIn("\n", obj["role_desc"])

        smart = 'Here is the result: {“target_desc”: “the tall man”, “shot_note”: “ok”}'
        obj2 = comfy_llm._parse_llm_json(smart)
        self.assertEqual(obj2["target_desc"], "the tall man")

    def test_six_analysis_json_reads_escaped_quotes(self) -> None:
        raw = json.dumps({
            "cast": [{"pic": 1, "desc": 'a man with a "scar" on his cheek'}],
            "shots": [{"action": "walks \"forward\""}],
            "style": "cinematic",
        }, ensure_ascii=False)
        an = comfy_llm._six_analysis_json("```json\n" + raw + "\n```")
        self.assertIsNotNone(an)
        self.assertIn('"scar"', an["cast"][0]["desc"])

    def test_parse_llm_json_accepts_array_roots_comments_and_python_style(self) -> None:
        arr = 'Here are the people: [{"id": 1, "desc": "man, short hair, red jacket"}]'
        obj = comfy_llm._parse_llm_json(arr, list_key="persons")
        self.assertEqual(obj["persons"][0]["desc"], "man, short hair, red jacket")

        py = "{'persons': [{'id': 1, 'desc': 'man, short hair, red jacket'}], 'target_desc': 'man, short hair, red jacket', 'shot_note': 'ok',}"
        obj2 = comfy_llm._parse_llm_json(py)
        self.assertEqual(obj2["persons"][0]["id"], 1)

        commented = '// analysis\n{"persons": [{"id": 1, "desc": "man, short hair, red jacket"}], /* note */ "target_desc": "man, short hair, red jacket", "shot_note": "ok"}'
        obj3 = comfy_llm._parse_llm_json(commented)
        self.assertEqual(obj3["target_desc"], "man, short hair, red jacket")


class AnalyzeMediaMultiPersonTests(unittest.TestCase):
    def test_video_analysis_returns_all_persons_and_handles_cuts_and_angles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            up = Path(td) / "uploads"
            up.mkdir()
            vid = up / "guide.mp4"
            vid.write_bytes(b"MP4")
            captured: list[dict] = []
            payload = json.dumps({
                "persons": [
                    {"id": 1, "desc": "man in a red jacket, seen from the side"},
                    {"id": 2, "desc": "woman in a blue dress, back view"},
                ],
                "target_desc": "man in a red jacket",
                "shot_note": "检测到 2 位人物",
            })

            def fake_invoke(cfg, **kwargs):
                captured.append(kwargs)
                return payload, "mock-model"

            with (
                patch.object(studio_app, "load_config", return_value={
                    "llm_api_base": "https://api.example/v1",
                    "llm_api_key": "k",
                    "llm_model": "mock-model",
                }),
                patch.object(studio_app, "_llm_configured", return_value=True),
                patch.object(studio_app, "_ensure_upload_path", side_effect=lambda p: Path(p)),
                patch.object(studio_app, "_video_frames_to_data_uri", return_value="data:image/png;base64,AA=="),
                patch.object(studio_app, "_invoke_llm_chat", side_effect=fake_invoke),
            ):
                res = studio_app.run_analyze_media(schemas.AnalyzeMediaReq(guide_video=str(vid)))

            self.assertEqual([p["desc"] for p in res["persons"]], [
                "man in a red jacket, seen from the side",
                "woman in a blue dress, back view",
            ])
            self.assertEqual(res["person_count"], 2)
            sys_prompt = captured[0]["messages"][0]["content"]
            self.assertIn("hard cuts", sys_prompt)
            self.assertIn("side view", sys_prompt)
            self.assertIn("back view", sys_prompt)
            self.assertIn("not all visible in the same frame", sys_prompt)
            self.assertIn("8-16 words", sys_prompt)
            self.assertIn("salient", sys_prompt)
            self.assertIn("sleeve/trouser length", sys_prompt)
            self.assertIn("screen position or visible side changes", sys_prompt)
            self.assertIn("center front-facing or left side-facing", sys_prompt)
            self.assertIn("position+facing", sys_prompt)
            self.assertIn("both eyes are visible at the same time", sys_prompt)
            self.assertIn("back-facing means zero eyes are visible", sys_prompt)
            self.assertIn('never return "" just because only one person is visible', sys_prompt)

    def test_video_analysis_retries_when_model_returns_unparseable_text(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            up = Path(td) / "uploads"
            up.mkdir()
            vid = up / "guide.mp4"
            vid.write_bytes(b"MP4")
            calls: list[dict] = []

            def fake_invoke(cfg, **kwargs):
                calls.append(kwargs)
                if len(calls) == 1:
                    return "I found one person, but the JSON is missing here.", "mock-model"
                return json.dumps({
                    "persons": [{"id": 1, "desc": "man, short hair, red jacket"}],
                    "target_desc": "man, short hair, red jacket",
                    "shot_note": "检测到 1 位人物",
                }), "mock-model"

            with (
                patch.object(studio_app, "load_config", return_value={
                    "llm_api_base": "https://api.example/v1",
                    "llm_api_key": "k",
                    "llm_model": "mock-model",
                }),
                patch.object(studio_app, "_llm_configured", return_value=True),
                patch.object(studio_app, "_ensure_upload_path", side_effect=lambda p: Path(p)),
                patch.object(studio_app, "_video_frames_to_data_uri", return_value="data:image/png;base64,AA=="),
                patch.object(studio_app, "_invoke_llm_chat", side_effect=fake_invoke),
            ):
                res = studio_app.run_analyze_media(schemas.AnalyzeMediaReq(guide_video=str(vid)))

            self.assertEqual(len(calls), 2)
            self.assertEqual(res["persons"][0]["desc"], "man, short hair, red jacket")
            self.assertIn("JSON repair tool", calls[1]["messages"][0]["content"])

    def test_role_analysis_describes_side_and_back_views_of_a_turnaround(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            up = Path(td) / "uploads"
            up.mkdir()
            img = up / "sheet.png"
            img.write_bytes(b"PNG")
            captured: list[dict] = []

            def fake_invoke(cfg, **kwargs):
                captured.append(kwargs)
                return json.dumps({"role_desc": "knight", "char_type": "realistic", "is_turnaround": True}), "mock-model"

            with (
                patch.object(studio_app, "load_config", return_value={
                    "llm_api_base": "https://api.example/v1",
                    "llm_api_key": "k",
                    "llm_model": "mock-model",
                }),
                patch.object(studio_app, "_llm_configured", return_value=True),
                patch.object(studio_app, "_ensure_upload_path", side_effect=lambda p: Path(p)),
                patch.object(studio_app, "_image_to_data_uri", return_value="data:image/png;base64,AA=="),
                patch.object(studio_app, "_invoke_llm_chat", side_effect=fake_invoke),
            ):
                res = studio_app.run_analyze_media(schemas.AnalyzeMediaReq(role_image=str(img)))

            self.assertTrue(res["is_turnaround"])
            sys_prompt = captured[0]["messages"][0]["content"]
            self.assertIn("side and back views", sys_prompt)
            self.assertIn("SAME person", sys_prompt)


class MultiCharacterPromptTests(unittest.TestCase):
    def test_build_swap_prompt_maps_each_character_slot(self) -> None:
        p6 = generation_runner._build_swap_prompt(
            role_desc="a young knight in silver armor",
            target_desc="man in the red jacket",
            prompt_style="h3_6section",
            extra_count=1,
            extra_ref_roles=["character"],
            extra_ref_targets=["woman in the blue dress"],
            extra_ref_descs=["a princess in a golden gown"],
            is_viggle_swap=True,
        )
        self.assertIn("<Subject 1> is the character from <Picture 1>", p6)
        self.assertIn("<Picture 1>", p6)
        self.assertIn("<Subject 2>", p6)
        self.assertIn("<Picture 2>", p6)
        self.assertIn("the man in the red jacket", p6)
        self.assertIn("the woman in the blue dress", p6)
        self.assertIn("subject_definitions:", p6)
        self.assertIn("retention_analysis:", p6)
        self.assertIn("<Video 1> (source video editing): fully_preserved", p6)
        self.assertIn("<Subject 1> (throughout [Shot 1]): fully_preserved", p6)
        self.assertIn("<Subject 2> (throughout [Shot 1]): fully_preserved", p6)
        self.assertIn("In every frame, from the first to the last", p6)
        self.assertIn("Only these characters change", p6)
        self.assertNotIn("attribute_transfer", p6)
        self.assertNotIn("Replace ", p6)
        self.assertIn("a princess in a golden gown", p6)

        # Even when caller passes concise, Viggle Remake always emits the required six-section prompt.
        concise = generation_runner._build_swap_prompt(
            role_desc="a young knight",
            target_desc="man in red",
            prompt_style="concise",
            extra_count=1,
            extra_ref_roles=["character"],
            extra_ref_targets=["woman in blue"],
            extra_ref_descs=["a princess"],
            is_viggle_swap=True,
        )
        self.assertIn("subject_definitions:", concise)
        self.assertIn("<Picture 1>", concise)
        self.assertIn("<Picture 2>", concise)

    def test_single_character_viggle_swap_also_uses_six_section_target_description(self) -> None:
        p = generation_runner._build_swap_prompt(
            role_desc="silver-haired knight in black armor",
            target_desc="woman in red jacket",
            prompt_style="concise",
            is_viggle_swap=True,
        )
        self.assertIn("subject_definitions:", p)
        self.assertIn("<Subject 1>", p)
        self.assertIn("<Picture 1>", p)
        self.assertIn("the woman in red jacket", p)
        self.assertNotIn("<Picture 2>", p)
        self.assertNotIn("<Subject 2>", p)
        self.assertNotIn("attribute_transfer", p)
        self.assertNotIn("Replace ", p)

    def test_non_character_extra_refs_keep_auxiliary_role_and_do_not_steal_subjects(self) -> None:
        p = generation_runner._build_swap_prompt(
            role_desc="a courier in a yellow raincoat",
            target_desc="man in a black hoodie",
            extra_count=1,
            extra_ref_roles=["bg"],
            is_viggle_swap=True,
        )
        self.assertIn("<Picture 1>", p)
        self.assertIn("<Picture 2>", p)
        self.assertIn("partially_preserved", p)
        self.assertNotIn("<Subject 2>", p)
        self.assertNotIn("<Subject 2> is", p)

    def test_non_character_extra_keeps_target_mapping_alignment(self) -> None:
        # Slot 2 (Picture 2) is bg (auxiliary), slot 3 (Picture 3) is character 2:
        # <Subject 2> must bind to <Picture 3>, NOT <Picture 2>.
        chars, aux = generation_runner._resolve_char_slots(
            role_desc="hero",
            target_desc="man in red",
            extra_count=2,
            extra_ref_roles=["bg", "character"],
            extra_ref_targets=["background only", "woman in blue"],
            extra_ref_descs=["street", "princess"],
        )
        self.assertEqual(len(chars), 2)
        self.assertEqual(chars[1]["pic"], "3")
        self.assertEqual(chars[1]["target"], "woman in blue")
        self.assertEqual(aux, [(2, "bg")])

    def test_exact_picture_numbering_when_role1_absent(self) -> None:
        chars, _ = generation_runner._resolve_char_slots(
            role_desc="",
            target_desc="",
            extra_count=1,
            extra_ref_roles=["character"],
            extra_ref_targets=["woman in blue"],
            extra_ref_descs=["princess"],
            include_role1=False,
        )
        self.assertEqual(len(chars), 1)
        self.assertEqual(chars[0]["pic"], "1")

    def test_core_visual_cues_are_formatted_naturally(self) -> None:
        p = generation_runner._build_swap_prompt(
            role_desc="a young knight",
            target_desc="man, short hair, red jacket",
            prompt_style="h3_6section",
            extra_count=1,
            extra_ref_roles=["character"],
            extra_ref_targets=["woman, long hair, blue dress"],
            extra_ref_descs=["a princess"],
            is_viggle_swap=True,
        )
        self.assertIn("the man with short hair and red jacket", p)
        self.assertIn("the woman with long hair and blue dress", p)

    def test_compose_six_section_supports_multiple_character_pictures(self) -> None:
        composed = comfy_llm._compose_six_section(
            {
                "style": "cinematic",
                "scene": "old street",
                "cast": [
                    {"pic": 1, "desc": "knight in silver armor"},
                    {"pic": 2, "desc": "princess in golden gown"},
                ],
                "shots": [{"framing": "wide", "camera": "track", "action": "walk", "sound": ""}],
            },
            pic_count=2,
            extra_ref_roles=["character"],
            character_targets=["man in red", "woman in blue"],
        )
        self.assertIn("<Subject 1> is the replacement character from <Picture 1>", composed)
        self.assertIn("<Subject 2> is the replacement character from <Picture 2>", composed)
        self.assertIn("<Subject 1> replaces the man in red in <Video 1>", composed)
        self.assertIn("<Subject 2> replaces the woman in blue in <Video 1>", composed)
        self.assertIn("the man in red becomes <Subject 1>", composed)
        self.assertIn("the woman in blue becomes <Subject 2>", composed)
        self.assertIn("In every frame, the man in red is this same <Subject 1> exactly as in <Picture 1>", composed)
        self.assertIn("Only these 2 people change", composed)
        self.assertNotIn("attribute_transfer", composed)
        self.assertNotIn("ZERO <Subject 2>", composed)


class WatchPromptMultiCharacterTests(unittest.TestCase):
    def test_viggle_watch_prompt_builds_multi_character_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            up = Path(td) / "uploads"
            up.mkdir()
            role = up / "role.png"
            extra = up / "extra.png"
            vid = up / "guide.mp4"
            role.write_bytes(b"PNG")
            extra.write_bytes(b"PNG")
            vid.write_bytes(b"MP4")
            captured: list[dict] = []

            def fake_invoke(cfg, **kwargs):
                captured.append(kwargs)
                return json.dumps({
                    "char_type": "realistic",
                    "is_turnaround": False,
                    "target_desc": "man in red",
                    "style": "live-action",
                    "scene": "studio",
                    "cast": [
                        {"pic": 1, "desc": "knight in silver armor"},
                        {"pic": 2, "desc": "princess in golden gown"},
                    ],
                    "character_targets": [
                        {"pic": 1, "target": "man in red jacket"},
                        {"pic": 2, "target": "woman in blue dress"},
                    ],
                    "shots": [{"framing": "wide", "camera": "track", "action": "dance", "sound": ""}],
                    "soundscape": "music",
                    "music": "N/A",
                }), "mock-model"

            with (
                patch.object(studio_app, "load_config", return_value={
                    "llm_api_base": "https://api.example/v1",
                    "llm_api_key": "k",
                    "llm_model": "mock-model",
                }),
                patch.object(studio_app, "_llm_configured", return_value=True),
                patch.object(studio_app, "_ensure_upload_path", side_effect=lambda p: Path(p)),
                patch.object(studio_app, "_image_to_data_uri", return_value="data:image/png;base64,AA=="),
                patch.object(studio_app, "_video_frames_to_data_uri", return_value="data:image/png;base64,AA=="),
                patch.object(studio_app, "_invoke_llm_chat", side_effect=fake_invoke),
            ):
                res = studio_app.run_swap_watch_prompt(schemas.SwapWatchReq(
                    role_image=str(role),
                    guide_video=str(vid),
                    extra_images=[str(extra)],
                    extra_ref_roles=["character"],
                    extra_ref_targets=["woman in blue dress"],
                    extra_ref_descs=["princess"],
                    swap_engine="viggle_swap",
                    prompt_style="h3_6section",
                ))

            sys_prompt = captured[0]["messages"][0]["content"]
            self.assertIn("DIFFERENT replacement characters", sys_prompt)
            self.assertIn("hard cuts", sys_prompt)
            self.assertIn("character_targets", sys_prompt)
            self.assertIn("8-16 word", sys_prompt)
            self.assertIn("most visually salient", sys_prompt)
            self.assertIn("screen position or visible side changes", sys_prompt)
            self.assertIn("center front-facing or left side-facing", sys_prompt)
            self.assertIn("position+facing", sys_prompt)
            self.assertIn("both eyes are visible at the same time", sys_prompt)
            self.assertIn("back-facing means zero eyes are visible", sys_prompt)
            self.assertIn("<Subject 2> is the character from <Picture 2>", res["prompt"])
            self.assertIn("plays the role of the woman in blue dress from <Video 1>", res["prompt"])
            self.assertIn("the woman in blue dress becomes <Subject 2>", res["prompt"])
            self.assertEqual(res["meta"]["character_targets"][1]["target"], "woman in blue dress")




class RoleOneBindingRegressionTests(unittest.TestCase):
    def test_concise_watch_prompt_includes_position_facing_or_rule(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            up = Path(td)
            role, vid = up / "role.png", up / "guide.mp4"
            role.write_bytes(b"X")
            vid.write_bytes(b"X")
            captured: list[dict] = []

            def fake_invoke(cfg, **kwargs):
                captured.append(kwargs)
                meta = json.dumps({"char_type": "realistic", "is_turnaround": False, "target_desc": "man in red"})
                return f"META {meta}\nReplace the man in red in <Video 1> with the character from <Picture 1>.", "mock-model"

            with (
                patch.object(studio_app, "load_config", return_value={"llm_api_base": "https://api.example/v1", "llm_api_key": "k", "llm_model": "m"}),
                patch.object(studio_app, "_llm_configured", return_value=True),
                patch.object(studio_app, "_ensure_upload_path", side_effect=lambda p: Path(p)),
                patch.object(studio_app, "_image_to_data_uri", return_value="data:image/png;base64,AA=="),
                patch.object(studio_app, "_video_frames_to_data_uri", return_value="data:image/png;base64,AA=="),
                patch.object(studio_app, "_invoke_llm_chat", side_effect=fake_invoke),
            ):
                studio_app.run_swap_watch_prompt(schemas.SwapWatchReq(
                    role_image=str(role), guide_video=str(vid),
                    swap_engine="ref2va", prompt_style="concise",
                ))
            sys_prompt = captured[0]["messages"][0]["content"]
            self.assertIn("screen position or visible side changes", sys_prompt)
            self.assertIn("center front-facing or left side-facing", sys_prompt)
            self.assertIn("position+facing", sys_prompt)
            self.assertIn("both eyes are visible at the same time", sys_prompt)
            self.assertIn("back-facing means zero eyes are visible", sys_prompt)

    def test_watch_prompt_user_target_for_role1_wins_and_is_returned_in_meta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            up = Path(td)
            role, extra, vid = up / "role.png", up / "extra.png", up / "guide.mp4"
            for f in (role, extra, vid):
                f.write_bytes(b"X")

            def fake_invoke(cfg, **kwargs):
                return json.dumps({
                    "char_type": "realistic",
                    "is_turnaround": False,
                    "target_desc": "wrong guessed target",
                    "style": "live-action",
                    "scene": "street",
                    "cast": [{"pic": 1, "desc": "knight"}, {"pic": 2, "desc": "princess"}],
                    "character_targets": [{"pic": 1, "target": "wrong llm person"}, {"pic": 2, "target": "another wrong person"}],
                    "shots": [{"framing": "wide", "camera": "static", "action": "walk", "sound": ""}],
                    "soundscape": "wind",
                    "music": "N/A",
                }), "mock-model"

            with (
                patch.object(studio_app, "load_config", return_value={"llm_api_base": "https://api.example/v1", "llm_api_key": "k", "llm_model": "m"}),
                patch.object(studio_app, "_llm_configured", return_value=True),
                patch.object(studio_app, "_ensure_upload_path", side_effect=lambda p: Path(p)),
                patch.object(studio_app, "_image_to_data_uri", return_value="data:image/png;base64,AA=="),
                patch.object(studio_app, "_video_frames_to_data_uri", return_value="data:image/png;base64,AA=="),
                patch.object(studio_app, "_invoke_llm_chat", side_effect=fake_invoke),
            ):
                res = studio_app.run_swap_watch_prompt(schemas.SwapWatchReq(
                    role_image=str(role), guide_video=str(vid),
                    extra_images=[str(extra)], extra_ref_roles=["character"],
                    extra_ref_targets=["woman in blue"],
                    target_desc="man in red jacket with white cap",
                    notes="keep the neon rain background",
                    swap_engine="viggle_swap",
                    prompt_style="concise",  # Viggle forces h3_6section internally
                ))
            self.assertEqual(res["meta"]["target_desc"], "man in red jacket with white cap")
            self.assertEqual(res["meta"]["character_targets"][1]["target"], "woman in blue")
            self.assertEqual(res["meta"]["character_targets"][1]["extra_index"], 0)
            self.assertIn("subject_definitions:", res["prompt"])
            self.assertIn("the man in red jacket with white cap", res["prompt"])
            self.assertNotIn("neon rain background becomes", res["prompt"])

    def test_polish_prompt_for_viggle_includes_role1_mapping(self) -> None:
        captured: list[dict] = []

        def fake_chat(cfg, *, messages, **kw):
            captured.append({"messages": messages})
            return "subject_definitions:\n<Subject 1> is from <Picture 1>.\n\nsummary:\nok\n\nretention_analysis:\nok\n\ndetailed_description:\n[Shot 1] ok\n\noverall_soundscape:\nok\n\nnon_diegetic_music:\nN/A", "m"

        with (
            patch.object(studio_app, "load_config", return_value={"llm_api_base": "https://api.example/v1", "llm_api_key": "k", "llm_model": "m"}),
            patch.object(studio_app, "_invoke_llm_chat", side_effect=fake_chat),
        ):
            comfy_llm.run_polish_prompt(schemas.PolishPromptReq(
                mode="swap", raw_text="silver armor knight", prompt_style="concise",
                target_desc="man in red jacket", swap_engine="viggle_swap",
                extra_ref_count=1, extra_ref_roles=["character"],
                extra_ref_targets=["woman in blue coat"], extra_ref_descs=["princess"],
            ))
        sys_prompt = captured[0]["messages"][0]["content"]
        self.assertIn("<Picture 1> and plays the man in red jacket", sys_prompt)
        self.assertIn("<Picture 2> and plays the woman in blue coat", sys_prompt)
        self.assertIn("six sections", sys_prompt)
        self.assertNotIn("Replace the man in red jacket in <Video 1> with <Subject 1>", sys_prompt)


class MaintainerAuditFixesTests(unittest.TestCase):
    """Regression tests for bugs found comparing feat branch against upstream origin/main."""

    def test_parse_llm_json_never_raises_syntax_error_and_skips_schema_examples(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            comfy_llm._parse_llm_json('Here is: {"scene_desc": "beach", unclosed')
        self.assertNotIsInstance(ctx.exception, SyntaxError)
        with self.assertRaises(ValueError):
            comfy_llm._loads_json_lenient('{"a": [1, 2, unclosed')

        # Model outputs schema format example before the real answer -> prefer the real answer.
        raw = (
            'Example format: {"persons": [{"id": 1, "desc": "EXAMPLE"}]}\n'
            '```json\n{"persons": [{"id": 1, "desc": "woman in blue dress"}], "target_desc": "woman in blue"}\n```'
        )
        obj = comfy_llm._parse_llm_json(raw, any_keys=("persons",))
        self.assertEqual(obj["persons"][0]["desc"], "woman in blue dress")

        # _six_analysis_json must skip unrelated leading dicts and find the object with `cast`/`shots`.
        an = comfy_llm._six_analysis_json(
            '{"note": "thinking out loud"}\\n' + json.dumps({"cast": [{"pic": 1, "desc": "knight"}], "shots": [{"action": "run"}]})
        )
        self.assertIsNotNone(an)
        self.assertEqual(an["cast"][0]["desc"], "knight")

    def test_reframe_ai_analyze_returns_502_not_500_on_broken_json(self) -> None:
        from fastapi.testclient import TestClient
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            img = td_p / "frame.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            # Minimal valid PNG via PIL
            from PIL import Image
            Image.new("RGB", (64, 64), (80, 80, 80)).save(img)
            client = TestClient(studio_app.app, raise_server_exceptions=False)
            fake_cfg = {"llm_provider": "api", "llm_api_base": "http://127.0.0.1:1234/v1", "llm_api_key": "k", "llm_model": "m"}
            with (
                patch.object(studio_app, "load_config", return_value=fake_cfg),
                patch.object(studio_app, "_llm_configured", return_value=True),
                patch.object(studio_app, "_invoke_llm_chat", return_value=('Here is: {"scene_desc": "beach", unclosed', "m")),
            ):
                resp = client.post("/api/reframe/ai-analyze", json={
                    "canvas_path": str(img),
                    "mode": "erase",
                    "regions": [{"shape": "rect", "x": 5, "y": 5, "w": 20, "h": 20}],
                })
            self.assertEqual(resp.status_code, 502, resp.text)
            self.assertIn("不是有效 JSON", resp.json()["detail"])

    def test_watch_notes_are_not_treated_as_fixed_target(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            role, vid = Path(td) / "role.png", Path(td) / "v.mp4"
            role.write_bytes(b"X")
            vid.write_bytes(b"Y")
            fake_json = json.dumps({
                "char_type": "realistic", "is_turnaround": False,
                "target_desc": "woman in blue jacket", "style": "live action", "scene": "sunset street",
                "cast": [{"pic": 1, "desc": "knight"}], "shots": [{"action": "walk"}],
                "soundscape": "wind", "music": "N/A",
            })
            with (
                patch.object(studio_app, "load_config", return_value={"llm_api_base": "http://x", "llm_api_key": "k", "llm_model": "m"}),
                patch.object(studio_app, "_llm_configured", return_value=True),
                patch.object(studio_app, "_ensure_upload_path", side_effect=lambda p: Path(p)),
                patch.object(studio_app, "_image_to_data_uri", return_value="data:image/png;base64,AA=="),
                patch.object(studio_app, "_video_frames_to_data_uri", return_value="data:image/png;base64,BB=="),
                patch.object(studio_app, "_invoke_llm_chat", return_value=(fake_json, "m")),
            ):
                res = studio_app.run_swap_watch_prompt(schemas.SwapWatchReq(
                    role_image=str(role), guide_video=str(vid),
                    notes="背景换成黄昏，光线柔和一些",
                    swap_engine="viggle_swap",
                    prompt_style="h3_6section",
                ))
            self.assertEqual(res["meta"]["target_desc"], "woman in blue jacket")
            self.assertNotIn("背景换成黄昏", res["prompt"])
            self.assertIn("woman in blue jacket", res["prompt"])

    def test_ref2va_not_polluted_by_leftover_character_roles_or_viggle_pins(self) -> None:
        p = generation_runner._build_swap_prompt(
            role_desc="cyberpunk courier",
            target_desc="man in red",
            prompt_style="concise",
            blur_mode="head_only",
            extra_count=2,
            extra_ref_roles=["character", "character"],
            extra_ref_targets=["woman in blue", "girl in yellow"],
            is_viggle_swap=False,
        )
        # Must use the classic Ref2VA concise template and retain blur wording.
        self.assertNotIn("subject_definitions:", p)

        p6 = generation_runner._build_swap_prompt(
            role_desc="courier", target_desc="man in red", prompt_style="h3_6section",
            blur_mode="head_only", extra_count=1, extra_ref_roles=["character"], is_viggle_swap=False,
        )
        self.assertIn("the blurred man in red", p6)
        self.assertIn("attribute_transfer", p6)

    def test_partial_pins_distinguish_painted_frames_from_reference_sheets(self) -> None:
        p = generation_runner._build_swap_prompt(
            role_desc="silver knight", target_desc="man in red",
            extra_count=1, extra_ref_roles=["character"],
            extra_ref_targets=["woman in blue"], extra_ref_descs=["golden princess"],
            is_viggle_swap=True, pins_csv="none,0",
        )
        self.assertIn("<Picture 2> is also anchored as a keyframe at window frame 0", p)
        self.assertIn("<Picture 1> is an unpinned character reference image only.", p)
        # Remake text-only audio description should use plain source soundtrack wording.
        self.assertNotIn("<Audio 1>", p)
        self.assertIn("source soundtrack continues throughout", p)

        # Non-pinned bg + pinned character 1 (`0,none`): no `. and` sentence fragment.
        p_bg = generation_runner._build_swap_prompt(
            role_desc="knight", target_desc="man in red", keep_bg=True,
            extra_count=1, extra_ref_roles=["bg"], is_viggle_swap=True, pins_csv="0,none",
        )
        self.assertNotIn(". and ", p_bg)
        self.assertIn("The background setting changes to match <Picture 2>", p_bg)

    def test_viggle_polish_skips_non_character_indices_and_validates_six_headers(self) -> None:
        captured: list[dict] = []
        bad_out = "This is just a one-sentence replacement prompt with <Picture 1> and <Video 1>."
        good_out = (
            "subject_definitions:\n<Subject 1> is from <Picture 1>.\n\nsummary:\nx\n\n"
            "retention_analysis:\ny\n\ndetailed_description:\n[Shot 1] z\n\n"
            "overall_soundscape:\nw\n\nnon_diegetic_music:\nN/A"
        )
        seq = iter([bad_out, good_out])
        with (
            patch.object(studio_app, "load_config", return_value={"llm_api_base": "http://x", "llm_api_key": "k", "llm_model": "m"}),
            patch.object(studio_app, "_invoke_llm_chat", side_effect=lambda *a, **kw: (next(seq), "m")),
        ):
            from fastapi import HTTPException
            with self.assertRaises(HTTPException) as ctx:
                comfy_llm.run_polish_prompt(schemas.PolishPromptReq(
                    mode="swap", raw_text="knight", target_desc="man in red",
                    swap_engine="viggle_swap", extra_ref_count=3,
                    extra_ref_roles=["bg", "character", "prop"],
                    extra_ref_targets=["night city", "woman in blue coat", "sword"],
                    extra_ref_descs=["alley", "blue silk dress", "katana"],
                ))
            self.assertEqual(ctx.exception.status_code, 502)
            self.assertIn("六段式", ctx.exception.detail)

            comfy_llm.run_polish_prompt(schemas.PolishPromptReq(
                mode="swap", raw_text="knight", target_desc="man in red",
                swap_engine="viggle_swap", extra_ref_count=3,
                extra_ref_roles=["bg", "character", "prop"],
                extra_ref_targets=["night city", "woman in blue coat", "sword"],
                extra_ref_descs=["alley", "blue silk dress", "katana"],
            ))
        sys_prompt = comfy_llm._parse_llm_json  # placeholder to keep flake happy if linter unused
        cap: list[str] = []
        with (
            patch.object(studio_app, "load_config", return_value={"llm_api_base": "http://x", "llm_api_key": "k", "llm_model": "m"}),
            patch.object(studio_app, "_invoke_llm_chat", side_effect=lambda cfg, *, messages, **kw: (cap.append(messages[0]["content"]) or (good_out, "m"))),
        ):
            comfy_llm.run_polish_prompt(schemas.PolishPromptReq(
                mode="swap", raw_text="knight", target_desc="man in red",
                swap_engine="viggle_swap", extra_ref_count=3,
                extra_ref_roles=["bg", "character", "prop"],
                extra_ref_targets=["night city", "woman in blue coat", "sword"],
                extra_ref_descs=["alley", "blue silk dress", "katana"],
            ))
        text = cap[-1]
        self.assertIn("<Picture 3> and plays the woman in blue coat from <Video 1> (blue silk dress)", text)
        self.assertNotIn("<Picture 2> and plays", text)
        self.assertNotIn("sword", text.split("Exact role mapping")[1].split("In subject_definitions")[0])

    def test_role1_absent_extra_picture_number_in_swap_prompt(self) -> None:
        p = generation_runner._build_swap_prompt(
            role_desc="", target_desc="", extra_count=2,
            extra_ref_roles=["character", "bg"], extra_ref_targets=["woman in blue", "night street"],
            is_viggle_swap=True, include_role1=False,
        )
        self.assertIn("<Subject 1> is the character from <Picture 1>", p)
        self.assertIn("<Picture 2> is the new background", p)
        self.assertIn("plays the role of the woman in blue", p)


class Round2AuditFixesTests(unittest.TestCase):
    """Tests for issues reported by independent context-free subagents + user feedback."""

    def test_analyze_media_salvages_truncated_json_without_llm_roundtrip(self) -> None:
        truncated = (
            '```json\n{"persons": [{"id": 1, "desc": "woman in a red coat with black hair"}, '
            '{"id": 2, "desc": "man in a blue jacket with glasses"}, {"id": 3, "desc": "boy in yellow'
        )
        calls: list[int] = []
        with (
            patch.object(studio_app, "load_config", return_value={"llm_api_base": "http://x", "llm_api_key": "k", "llm_model": "m"}),
            patch.object(studio_app, "_llm_configured", return_value=True),
            patch.object(studio_app, "_ensure_upload_path", side_effect=lambda p: Path(p)),
            patch.object(studio_app, "_video_frames_to_data_uri", return_value="data:image/png;base64,AA=="),
            patch.object(studio_app, "_invoke_llm_chat", side_effect=lambda *a, **kw: (calls.append(1) or (truncated, "m"))),
        ):
            res = studio_app.run_analyze_media(schemas.AnalyzeMediaReq(guide_video="v.mp4"))
        self.assertEqual(len(calls), 1, "local salvage must recover truncated JSON without extra LLM call")
        self.assertEqual(len(res["persons"]), 3)
        self.assertEqual(res["persons"][:2], [
            {"id": 1, "desc": "woman in a red coat with black hair"},
            {"id": 2, "desc": "man in a blue jacket with glasses"},
        ])
        self.assertEqual(res["target_desc"], "woman in a red coat with black hair")

    def test_analyze_media_falls_back_to_prose_list_when_all_json_attempts_fail(self) -> None:
        prose = (
            "I found these people in the video:\n"
            "1. woman in red coat with short black hair\n"
            "2. man in blue denim jacket and white cap\n"
            "3. girl with yellow raincoat\n"
        )
        with (
            patch.object(studio_app, "load_config", return_value={"llm_api_base": "http://x", "llm_api_key": "k", "llm_model": "m"}),
            patch.object(studio_app, "_llm_configured", return_value=True),
            patch.object(studio_app, "_ensure_upload_path", side_effect=lambda p: Path(p)),
            patch.object(studio_app, "_video_frames_to_data_uri", return_value="data:image/png;base64,AA=="),
            patch.object(studio_app, "_invoke_llm_chat", return_value=(prose, "m")),
        ):
            res = studio_app.run_analyze_media(schemas.AnalyzeMediaReq(guide_video="v.mp4"))
        self.assertEqual(len(res["persons"]), 3)
        self.assertEqual(res["persons"][1]["desc"], "man in blue denim jacket and white cap")

    def test_watch_prompt_never_500s_on_scalar_json_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            role, vid = Path(td) / "r.png", Path(td) / "v.mp4"
            role.write_bytes(b"X")
            vid.write_bytes(b"Y")
            for bad_fields in (
                {"character_targets": 123, "shots": 2, "cast": 1, "scene": "street"},
                {"shots": True, "character_targets": True},
            ):
                payload = json.dumps({"char_type": "realistic", "target_desc": "man in red", **bad_fields})
                with (
                    patch.object(studio_app, "load_config", return_value={"llm_api_base": "http://x", "llm_api_key": "k", "llm_model": "m"}),
                    patch.object(studio_app, "_llm_configured", return_value=True),
                    patch.object(studio_app, "_ensure_upload_path", side_effect=lambda p: Path(p)),
                    patch.object(studio_app, "_image_to_data_uri", return_value="data:image/png;base64,AA=="),
                    patch.object(studio_app, "_video_frames_to_data_uri", return_value="data:image/png;base64,BB=="),
                    patch.object(studio_app, "_invoke_llm_chat", return_value=(payload, "m")),
                ):
                    res = studio_app.run_swap_watch_prompt(schemas.SwapWatchReq(
                        role_image=str(role), guide_video=str(vid), swap_engine="viggle_swap",
                    ))
                self.assertIn("subject_definitions:", res["prompt"])

    def test_parse_llm_json_ignores_schema_example_before_or_after_real_answer(self) -> None:
        real = '{"scene": "REAL kitchen", "cast": [{"pic": 1, "desc": "real knight"}]}'
        schema = '{"scene": "string", "shots": []}'
        for combo in (f"{real}\nSchema: {schema}", f"{schema}\n{real}", f"```json\n{schema}\n```\n```json\n{real}\n```"):
            an = comfy_llm._six_analysis_json(combo)
            self.assertIsNotNone(an)
            self.assertEqual(an.get("scene"), "REAL kitchen")

    def test_polish_six_header_check_ignores_prose_mentions_and_bold_headers(self) -> None:
        # Preamble mentioning `summary:` + markdown-bold headers must pass cleanly (bold stripped).
        good_bold = (
            "Sure, here is the summary: a dance video.\n"
            "**subject_definitions:**\n<Subject 1> from <Picture 1>.\n\n"
            "**summary:**\nx\n\n**retention_analysis:**\ny\n\n"
            "**detailed_description:**\n[Shot 1] z\n\n**overall_soundscape:**\nw\n\n**non_diegetic_music:**\nN/A"
        )
        with (
            patch.object(studio_app, "load_config", return_value={"llm_api_base": "http://x", "llm_api_key": "k", "llm_model": "m"}),
            patch.object(studio_app, "_invoke_llm_chat", return_value=(good_bold, "m")),
        ):
            res = comfy_llm.run_polish_prompt(schemas.PolishPromptReq(
                mode="swap", raw_text="knight", swap_engine="viggle_swap", target_desc="man in red",
            ))
        self.assertNotIn("**", res["prompt"])
        self.assertIn("subject_definitions:", res["prompt"])

        # Missing `non_diegetic_music` section must NOT pass merely because prose mentions it later.
        fake_missing = (
            "subject_definitions:\nA\n\nsummary:\nB\n\nretention_analysis:\nC\n\n"
            "detailed_description:\n[Shot 1] D\n\noverall_soundscape:\nE\n\nNote: non_diegetic_music: N/A"
        )
        from fastapi import HTTPException
        with (
            patch.object(studio_app, "load_config", return_value={"llm_api_base": "http://x", "llm_api_key": "k", "llm_model": "m"}),
            patch.object(studio_app, "_invoke_llm_chat", return_value=(fake_missing, "m")),
        ):
            with self.assertRaises(HTTPException) as ctx:
                comfy_llm.run_polish_prompt(schemas.PolishPromptReq(
                    mode="swap", raw_text="knight", swap_engine="viggle_swap", target_desc="man in red",
                ))
            self.assertEqual(ctx.exception.status_code, 502)

        # Non-swap mode with leftover swap_engine='viggle_swap' must NOT hit Viggle six-section branch.
        with (
            patch.object(studio_app, "load_config", return_value={"llm_api_base": "http://x", "llm_api_key": "k", "llm_model": "m"}),
            patch.object(studio_app, "_invoke_llm_chat", return_value=("Remove the wind turbine on the hill.", "m")),
        ):
            res_edit = comfy_llm.run_polish_prompt(schemas.PolishPromptReq(
                mode="viggle_edit", raw_text="remove turbines", swap_engine="viggle_swap",
            ))
        self.assertIn("Remove the wind turbine", res_edit["prompt"])

    def test_polish_mapping_uses_role_desc_not_multi_character_draft(self) -> None:
        cap: list[str] = []
        good = (
            "subject_definitions:\nA\nsummary:\nB\nretention_analysis:\nC\n"
            "detailed_description:\n[Shot 1] D\noverall_soundscape:\nE\nnon_diegetic_music:\nN/A"
        )
        with (
            patch.object(studio_app, "load_config", return_value={"llm_api_base": "http://x", "llm_api_key": "k", "llm_model": "m"}),
            patch.object(studio_app, "_invoke_llm_chat", side_effect=lambda cfg, *, messages, **kw: (cap.append(messages[0]["content"]) or (good, "m"))),
        ):
            comfy_llm.run_polish_prompt(schemas.PolishPromptReq(
                mode="swap", raw_text="girl in blue; boy in green", target_desc="woman in red",
                role_desc="golden gown princess", extra_ref_count=1, extra_ref_roles=["character"],
                extra_ref_targets=["man in black"], extra_ref_descs=["blue suit"], swap_engine="viggle_swap",
            ))
        self.assertIn("plays the woman in red from <Video 1> (golden gown princess)", cap[-1])
        self.assertNotIn("(girl in blue; boy in green)", cap[-1])

    def test_pins_parser_matches_compiler_separators(self) -> None:
        self.assertEqual(generation_runner._parse_numeric_pin_pic_numbers("none 0", 3), [2])
        self.assertEqual(generation_runner._parse_numeric_pin_pic_numbers("0，12", 3), [1, 2])
        self.assertEqual(generation_runner._parse_numeric_pin_pic_numbers("off", 3), [])
        p = generation_runner._build_swap_prompt(
            role_desc="knight", target_desc="man in red", extra_count=1,
            extra_ref_roles=["character"], is_viggle_swap=True, pins_csv="0 0",
        )  # duplicate pins invalid per engine; should not mark bogus pins
        self.assertNotIn("anchored as a keyframe", p)

    def test_pure_refmod_swap_prompt_binds_refmod_picture_and_never_emits_empty_slots(self) -> None:
        p = generation_runner._build_swap_prompt(
            role_desc="silver armor knight", target_desc="man in red jacket",
            extra_count=0, is_viggle_swap=True, include_role1=False, has_visual_refmod=True,
        )
        # With 0 raw images, first visual RefMod is <Picture 1>.
        self.assertIn("<Subject 1> is the character from <Picture 1>", p)
        self.assertIn("silver armor knight", p)
        self.assertNotIn("in which , looking", p)

    def test_worker_passes_filtered_extra_images_and_pins_to_compile_swap_plan(self) -> None:
        """S1 regression: deleted extra file must not shift <Picture N> or trigger pins_count_mismatch."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            r1, r2, guide = td_p / "r1.png", td_p / "r2.png", td_p / "guide.mp4"
            missing = td_p / "deleted.png"
            r1.write_bytes(b"PNG"); r2.write_bytes(b"PNG"); guide.write_bytes(b"MP4")
            captured_plans: list = []
            written_prompts: list[str] = []
            out_fake = td_p / "out.mp4"
            out_fake.write_bytes(b"MP4")

            class FakeTasks:
                def log(self, m): pass
                def last_tela_error(self): return ""
                def run_cmd(self, cmd, **kw):
                    Path(cmd[-1]).write_bytes(b"MP4")
                    return 0

            def fake_compile(run_req, *a, **kw):
                captured_plans.append(run_req.model_copy())
                return {"effective": {"checkpoint": "fake.safetensors", "lora": "none", "use_window": False, "guide_mp": "0.28"},
                        "conflicts": [], "has_errors": False}

            req = schemas.SwapGenReq(
                swap_engine="viggle_swap", role_image=str(r1), guide_video=str(guide),
                extra_ref_images=[str(missing), str(r2)], extra_ref_roles=["character", "character"],
                extra_ref_targets=["target A", "target B"], extra_ref_descs=["desc missing", "desc r2"],
                pins="none,none,0", custom_prompt="",
            )
            fake_meta = {"duration": 4.0, "nb_frames": 96, "has_audio": True, "width": 720, "height": 1280, "suggested_aspect": "9:16", "suggested_size": "736x1312"}
            patches = [
                patch.object(generation_runner, "_enforce_worker_integrity", return_value=None),
                patch.object(studio_app, "TASKS", FakeTasks(), create=True),
                patch.object(studio_app, "probe_media_file", return_value=fake_meta, create=True),
                patch.object(studio_app, "find_tool", return_value="/usr/bin/ffmpeg", create=True),
                patch.object(studio_app, "scan_models_directory", return_value={}, create=True),
                patch.object(studio_app, "_parse_refmod_entries", return_value=[], create=True),
                patch.object(studio_app, "_write_utf8_prompt_file", side_effect=lambda kind, text: (written_prompts.append(text), Path(td) / f"{kind}.txt")[1], create=True),
                patch.object(studio_app, "_calc_h3_tail_pad_frames", return_value=(107, 11), create=True),
                patch.object(studio_app, "_compile_swap_plan", side_effect=fake_compile, create=True),
                patch.object(generation_runner, "compile_swap_plan", side_effect=fake_compile),
                patch.object(studio_app, "compile_swap_plan", side_effect=fake_compile, create=True),
                patch.object(studio_app, "_prepare_render_out_path", side_effect=lambda p: (p, False), create=True),
                patch.object(studio_app, "resolve_out_path", return_value=out_fake, create=True),
                patch.object(studio_app, "_execute_planned_tela_cmds", return_value=0, create=True),
                patch.object(studio_app, "_raise_if_plan_blocked", return_value=None, create=True),
                patch.object(studio_app, "_write_output_meta", return_value=None, create=True),
            ]
            for cm in patches:
                cm.start()
            try:
                generation_runner._worker_gen_swap(req, {"models_dir": ""}, {"gpu_cc": 86, "vram_gb": 16})
            except Exception:
                pass
            finally:
                for cm in reversed(patches):
                    cm.stop()

            self.assertTrue(captured_plans, "compile_swap_plan must be invoked")
            sent = captured_plans[0]
            self.assertEqual(sent.extra_ref_images, [str(r2)])
            self.assertEqual(sent.extra_ref_roles, ["character"])
            self.assertEqual(sent.extra_ref_targets, ["target B"])
            self.assertEqual(sent.extra_ref_descs, ["desc r2"])
            self.assertEqual(sent.pins, "none,0")
            prompt_text = written_prompts[0]
            self.assertIn("desc r2", prompt_text)
            self.assertNotIn("desc missing", prompt_text)

    def test_v11_qwen3vl_prompt_order_salvage_and_anti_bleed(self) -> None:
        # 1) Salvage single-quoted truncated dict, reversed key order, orphan </think>, and Chinese prose.
        weird = "reasoning...</think> {'persons': [{'desc': 'person on the left in olive-green military uniform', 'id': 1}, {'desc': 'person on the right in white lab coat"
        salvaged = comfy_llm._salvage_analyze_json(weird, has_role=False)
        self.assertIsNotNone(salvaged)
        self.assertEqual(len(salvaged["persons"]), 2)
        self.assertIn("olive-green military uniform", salvaged["persons"][0]["desc"])

        arr_trunc = '{"persons": ["person on the left in black suit", "person on the right in red dress"'
        salvaged_arr = comfy_llm._salvage_analyze_json(arr_trunc, has_role=False)
        self.assertIsNotNone(salvaged_arr)
        self.assertEqual(len(salvaged_arr["persons"]), 2)

        zh_prose = "人物1：左边穿军绿色制服戴帽子的男子\n人物2：右边穿白大褂戴眼镜的男子"
        extracted_zh = comfy_llm._extract_people_from_prose(zh_prose)
        self.assertEqual(len(extracted_zh), 2)
        self.assertIn("军绿色制服", extracted_zh[0]["desc"])

        # 2) Multi-character Viggle prompt explicitly states replaced source appearance is not kept + zero blending.
        p = generation_runner._build_swap_prompt(
            role_desc="anime girl in black-and-white Gothic Lolita dress",
            target_desc="person on the left in olive-green military uniform and cap",
            prompt_style="h3_6section",
            extra_count=1,
            extra_ref_roles=["character"],
            extra_ref_targets=["person on the right in white lab coat with glasses"],
            extra_ref_descs=["anime girl in royal-blue and white dress"],
            is_viggle_swap=True,
        )
        self.assertIn("original face, hair, body and clothing", p)
        self.assertIn("completely replaced", p)
        self.assertIn("completely separate from <Picture 2> with zero outfit, color, or hair blending", p)
        self.assertIn("completely separate from <Picture 1> with zero outfit, color, or hair blending", p)

    def test_v11_runtime_detects_auto_windowing_and_plan_warns_on_long_8g_remake(self) -> None:
        from studio.runtime import TaskManager

        tm = TaskManager()
        tm.log("tela: warning: context_window: auto-windowing enabled (single-pass needs ~7.9 GiB > 5.5 GiB VRAM budget; 4 windows of 141f, blend=auto).")
        self.assertTrue(any("自动切分了时间窗" in line for line in tm.history))

        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "models"
            _write_dit_safetensors(mdir / "diffusion_models" / "viggle_remake_swap_pruned_int8_convrot.safetensors")
            _write_text_encoder(
                mdir / "text_encoders" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                tensors={"model.layers.0.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}},
            )
            _write_dummy_safetensors(mdir / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors")
            _write_dummy_safetensors(mdir / "vae" / "minimax_h3_audio_vae_fp32.safetensors")
            cfg = _dummy_cfg(mdir)
            doc = _dummy_doc(
                vram_total_gb=8.0,
                vram_free_gb=7.0,
                gpu_cc=86,
                is_blackwell=False,
                recommended_precision="int8",
                tela_version="0.5.26",
            )
            req = schemas.SwapGenReq(
                swap_engine="viggle_swap",
                role_image="r1.png",
                extra_ref_images=["r2.png"],
                extra_ref_roles=["character"],
                guide_video="g.mp4",
                duration_mode="full",
                aspect="16:9",
                mp="0.57",
            )
            plan = studio_app.compile_swap_plan(
                req, cfg, doc,
                target_size="1024x576", clip_dur=17.9, final_audio="forced",
                guide_input_path_str="g.mp4", out_path_str="out.mp4", prompt_arg="@p.txt",
                is_preview=True,
            )
            self.assertTrue(plan["effective"]["engine_auto_window"])
            self.assertTrue(any(c["id"] == "remake_engine_auto_window" for c in plan["conflicts"]))

    def test_v13_keyframe_reference_slots_render_in_prompt(self) -> None:
        p = generation_runner._build_swap_prompt(
            role_desc="anime girl in black dress",
            target_desc="person on the left in olive-green uniform",
            prompt_style="h3_6section",
            extra_count=2,
            extra_ref_roles=["keyframe_mid", "outfit"],
            extra_ref_targets=["", ""],
            extra_ref_descs=["painted frame showing both characters at frame 12", "red embroidered jacket"],
            is_viggle_swap=True,
            pins_csv="none,12,none",
        )
        self.assertIn("<Picture 2> is a painted keyframe reference showing the target video at window frame 12", p)
        self.assertIn("It shows: painted frame showing both characters at frame 12.", p)
        self.assertIn("<Picture 2> (painted keyframe): reference", p)
        self.assertIn("<Picture 3> supplies only the outfit, clothing, and wearable styling details", p)


class VideoRecognitionThreeImageTests(unittest.TestCase):
    def test_video_analysis_sends_first_grid_last_frames(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            up = Path(td) / "uploads"
            up.mkdir()
            vid = up / "guide.mp4"
            vid.write_bytes(b"MP4")
            captured: list[dict] = []

            def fake_invoke(cfg, **kwargs):
                captured.append(kwargs)
                return json.dumps({
                    "persons": [{"id": 1, "desc": "man in red jacket"}],
                    "target_desc": "man in red jacket",
                    "shot_note": "检测到 1 位人物",
                }), "mock-model"

            with (
                patch.object(studio_app, "load_config", return_value={
                    "llm_api_base": "https://api.example/v1",
                    "llm_api_key": "k",
                    "llm_model": "mock-model",
                }),
                patch.object(studio_app, "_llm_configured", return_value=True),
                patch.object(studio_app, "_ensure_upload_path", side_effect=lambda p: Path(p)),
                patch.object(
                    studio_app,
                    "_video_frames_to_data_uri",
                    return_value=[
                        "data:image/png;base64,FF==",
                        "data:image/png;base64,GG==",
                        "data:image/png;base64,HH==",
                    ],
                ),
                patch.object(studio_app, "_invoke_llm_chat", side_effect=fake_invoke),
            ):
                res = studio_app.run_analyze_media(schemas.AnalyzeMediaReq(guide_video=str(vid)))

            self.assertTrue(res["ok"])
            sys_prompt = captured[0]["messages"][0]["content"]
            self.assertIn("three images from the SOURCE video", sys_prompt)
            user = captured[0]["messages"][1]["content"]
            imgs = [p for p in user if p.get("type") == "image_url"]
            self.assertEqual(len(imgs), 3)
            labels = [p.get("text", "") for p in user if p.get("type") == "text"]
            self.assertTrue(any("First frame of <Video 1>" in t for t in labels))
            self.assertTrue(any("sampled frame grid" in t for t in labels))
            self.assertTrue(any("Last frame of <Video 1>" in t for t in labels))

    def test_watch_prompt_sends_first_grid_last_video_frames(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            up = Path(td) / "uploads"
            up.mkdir()
            role = up / "role.png"
            extra = up / "extra.png"
            vid = up / "guide.mp4"
            for f in (role, extra, vid):
                f.write_bytes(b"X")
            captured: list[dict] = []

            def fake_invoke(cfg, **kwargs):
                captured.append(kwargs)
                return json.dumps({
                    "char_type": "realistic",
                    "is_turnaround": False,
                    "target_desc": "man in red",
                    "style": "live-action",
                    "scene": "studio",
                    "cast": [
                        {"pic": 1, "desc": "knight"},
                        {"pic": 2, "desc": "princess"},
                    ],
                    "character_targets": [
                        {"pic": 1, "target": "man in red"},
                        {"pic": 2, "target": "woman in blue"},
                    ],
                    "shots": [{"framing": "wide", "camera": "static", "action": "walk", "sound": ""}],
                    "soundscape": "wind",
                    "music": "N/A",
                }), "mock-model"

            with (
                patch.object(studio_app, "load_config", return_value={
                    "llm_api_base": "https://api.example/v1",
                    "llm_api_key": "k",
                    "llm_model": "mock-model",
                }),
                patch.object(studio_app, "_llm_configured", return_value=True),
                patch.object(studio_app, "_ensure_upload_path", side_effect=lambda p: Path(p)),
                patch.object(studio_app, "_image_to_data_uri", return_value="data:image/png;base64,AA=="),
                patch.object(
                    studio_app,
                    "_video_frames_to_data_uri",
                    return_value=[
                        "data:image/png;base64,FF==",
                        "data:image/png;base64,GG==",
                        "data:image/png;base64,HH==",
                    ],
                ),
                patch.object(studio_app, "_invoke_llm_chat", side_effect=fake_invoke),
            ):
                studio_app.run_swap_watch_prompt(schemas.SwapWatchReq(
                    role_image=str(role),
                    guide_video=str(vid),
                    extra_images=[str(extra)],
                    extra_ref_roles=["character"],
                    extra_ref_targets=["woman in blue"],
                    extra_ref_descs=["princess"],
                    swap_engine="viggle_swap",
                    prompt_style="h3_6section",
                ))

            sys_prompt = captured[0]["messages"][0]["content"]
            self.assertIn("the final three images are the <Video 1> first frame", sys_prompt)
            user = captured[0]["messages"][1]["content"]
            imgs = [p for p in user if p.get("type") == "image_url"]
            self.assertEqual(len(imgs), 5)
            labels = [p.get("text", "") for p in user if p.get("type") == "text"]
            self.assertTrue(any("<Video 1> first frame" in t for t in labels))
            self.assertTrue(any("<Video 1> sampled frame grid" in t for t in labels))
            self.assertTrue(any("<Video 1> last frame" in t for t in labels))


if __name__ == "__main__":
    unittest.main()
