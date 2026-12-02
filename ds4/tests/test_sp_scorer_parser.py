#!/usr/bin/env python3

import importlib.util
import pathlib
import subprocess
import sys
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
SCORER = ROOT / "scratch" / "sp_scorer.py"
SPEC = importlib.util.spec_from_file_location("sp_scorer", SCORER)
SCORER_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCORER_MODULE)


class DeepSeekTranscriptParserTest(unittest.TestCase):
    def test_compaction_summary_can_precede_retained_user_turn(self):
        prompt = (
            "<｜begin▁of▁sentence｜>system"
            "<｜User｜><compaction>summary</compaction>"
            "<｜User｜>continue the implementation"
            "<｜Assistant｜><think>"
        )

        _, messages, prompt_format = SCORER_MODULE._parse_target_prompt(prompt)

        self.assertEqual(prompt_format, "deepseek")
        self.assertEqual([m["role"] for m in messages], ["user", "user"])
        self.assertEqual(messages[0]["content"], "<compaction>summary</compaction>")
        self.assertEqual(messages[1]["content"], "continue the implementation")

    def test_literal_protocol_markers_inside_one_tool_result_are_data(self):
        payload = (
            "_USER = '<｜User｜>'\n"
            "_ASSISTANT = '<｜Assistant｜>'\n"
            "_EOS = '<｜end▁of▁sentence｜>'\n"
            "literal <think> and </think> and &lt;/tool_result>\n"
        )
        prompt = (
            "<｜begin▁of▁sentence｜>system"
            "<｜User｜>read the scorer"
            "<｜Assistant｜><think>checking</think>"
            "<｜DSML｜function_calls></｜DSML｜function_calls>"
            "<｜end▁of▁sentence｜>"
            f"<｜User｜><tool_result>{payload}</tool_result>"
            "<｜Assistant｜><think>"
        )

        system, messages, prompt_format = SCORER_MODULE._parse_target_prompt(prompt)

        self.assertEqual(system, "system")
        self.assertEqual(prompt_format, "deepseek")
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user"])
        self.assertEqual(messages[-1]["content"], f"<tool_result>{payload}</tool_result>")

    def test_literal_protocol_markers_inside_adjacent_tool_results_are_data(self):
        first = "source says <｜Assistant｜> and <｜end▁of▁sentence｜>"
        second = "docs say <｜User｜> and &lt;/tool_result>"
        tool_turn = (
            f"<tool_result>{first}</tool_result>"
            f"<tool_result>{second}</tool_result>"
        )
        prompt = (
            "<｜begin▁of▁sentence｜>system"
            "<｜User｜>read both files"
            "<｜Assistant｜></think>calling tools"
            "<｜end▁of▁sentence｜>"
            f"<｜User｜>{tool_turn}"
            "<｜Assistant｜><think>"
        )

        _, messages, _ = SCORER_MODULE._parse_target_prompt(prompt)

        self.assertEqual(messages[-1]["content"], tool_turn)
        self.assertEqual(messages[-1]["target_end"] - messages[-1]["target_start"],
                         len(tool_turn))

    def test_user_can_interrupt_after_tool_result(self):
        tool_turn = "<tool_result>partial investigation</tool_result>"
        prompt = (
            "<｜begin▁of▁sentence｜>system"
            "<｜User｜>inspect the repository"
            "<｜Assistant｜></think>calling a tool"
            "<｜end▁of▁sentence｜>"
            f"<｜User｜>{tool_turn}"
            "<｜User｜>stop that and answer me"
            "<｜Assistant｜><think>"
        )

        _, messages, _ = SCORER_MODULE._parse_target_prompt(prompt)

        self.assertEqual(
            [m["role"] for m in messages],
            ["user", "assistant", "user", "user"],
        )
        self.assertEqual(messages[-2]["content"], tool_turn)
        self.assertEqual(messages[-1]["content"], "stop that and answer me")

    def test_malformed_tool_result_is_a_structure_error(self):
        prompt = (
            "<｜begin▁of▁sentence｜>system"
            "<｜User｜><tool_result>missing close"
            "<｜Assistant｜><think>"
        )
        with self.assertRaises(SCORER_MODULE.TargetPromptStructureError):
            SCORER_MODULE._parse_target_prompt(prompt)

    def test_arbitrary_data_after_tool_result_is_a_structure_error(self):
        prompt = (
            "<｜begin▁of▁sentence｜>system"
            "<｜User｜><tool_result>result</tool_result>garbage"
            "<｜Assistant｜><think>"
        )
        with self.assertRaises(SCORER_MODULE.TargetPromptStructureError):
            SCORER_MODULE._parse_target_prompt(prompt)

    def test_cli_fails_open_before_loading_draft_model(self):
        prompt = (
            "<｜begin▁of▁sentence｜>system"
            "<｜User｜>hello<｜Assistant｜>answer"
            "<｜end▁of▁sentence｜>unrecognized tail"
        )
        with tempfile.TemporaryDirectory() as tmp:
            prompt_path = pathlib.Path(tmp) / "prompt.txt"
            output_path = pathlib.Path(tmp) / "output.txt"
            prompt_path.write_text(prompt)
            result = subprocess.run(
                [sys.executable, str(SCORER), "--prompt-file", str(prompt_path),
                 "--model", str(pathlib.Path(tmp) / "model-does-not-exist"),
                 "--out", str(output_path)],
                text=True, capture_output=True, check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("target prompt unchanged", result.stderr)
            self.assertEqual(output_path.read_text(), prompt)

    def test_cli_skips_small_parsed_source_before_loading_draft_model(self):
        prompt = (
            "<｜begin▁of▁sentence｜>" + ("protected system context " * 4096) +
            "<｜User｜>summarize the preceding context"
            "<｜Assistant｜><think>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            prompt_path = pathlib.Path(tmp) / "prompt.txt"
            output_path = pathlib.Path(tmp) / "output.txt"
            prompt_path.write_text(prompt)
            result = subprocess.run(
                [sys.executable, str(SCORER), "--prompt-file", str(prompt_path),
                 "--model", str(pathlib.Path(tmp) / "model-does-not-exist"),
                 "--min-source-bytes", "32768", "--out", str(output_path)],
                text=True, capture_output=True, check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("target bytes selectable", result.stderr)
            self.assertIn("below min-source-bytes=32768", result.stderr)
            self.assertEqual(output_path.read_text(), prompt)


class GLMTranscriptParserTest(unittest.TestCase):
    def test_compaction_summary_can_precede_retained_user_turn(self):
        prompt = (
            "[gMASK]<sop><|system|>tools"
            "<|user|><compaction>summary</compaction>"
            "<|user|>continue the implementation"
            "<|assistant|><think>"
        )

        _, messages, prompt_format = SCORER_MODULE._parse_target_prompt(
            prompt, target_syntax="glm"
        )

        self.assertEqual(prompt_format, "glm")
        self.assertEqual([m["role"] for m in messages], ["user", "user"])
        self.assertEqual(messages[0]["content"], "<compaction>summary</compaction>")
        self.assertEqual(messages[1]["content"], "continue the implementation")

    def test_single_user_high_reasoning_prompt(self):
        prompt = (
            "[gMASK]<sop>"
            "<|system|>Reasoning Effort: High"
            "<|system|>You are helpful."
            "<|user|>Explain the result."
            "<|assistant|><think>"
        )

        system, messages, prompt_format = SCORER_MODULE._parse_target_prompt(
            prompt, target_syntax="glm"
        )

        self.assertEqual(prompt_format, "glm")
        self.assertEqual(
            system, "Reasoning Effort: High\n\nYou are helpful."
        )
        self.assertEqual([m["role"] for m in messages], ["user"])
        self.assertEqual(messages[0]["content"], "Explain the result.")

    def test_multiturn_tool_protocol_remains_inside_semantic_ranges(self):
        tool_call = (
            "<think>inspect</think>"
            "<tool_call>read<arg_key>path</arg_key>"
            "<arg_value>/tmp/a</arg_value></tool_call>"
        )
        tool_response = (
            "<tool_response>literal &lt;/tool_response> plus "
            "<|user|> text</tool_response>"
        )
        prompt = (
            "[gMASK]<sop><|system|>tools"
            "<|user|>read it"
            f"<|assistant|>{tool_call}"
            f"<|observation|>{tool_response}"
            "<|assistant|><think>"
        )

        _, messages, prompt_format = SCORER_MODULE._parse_target_prompt(
            prompt, target_syntax="glm"
        )

        self.assertEqual(prompt_format, "glm")
        self.assertEqual(
            [m["role"] for m in messages], ["user", "assistant", "user"]
        )
        self.assertEqual(messages[1]["content"], tool_call)
        self.assertEqual(messages[2]["content"], tool_response)

    def test_adjacent_tool_responses_are_one_observation(self):
        observation = (
            "<tool_response>one</tool_response>"
            "<tool_response>two</tool_response>"
        )
        prompt = (
            "[gMASK]<sop><|user|>call both"
            "<|assistant|><think></think>calls"
            f"<|observation|>{observation}"
            "<|assistant|><think></think>"
        )

        _, messages, _ = SCORER_MODULE._parse_target_prompt(
            prompt, target_syntax="glm"
        )

        self.assertEqual(messages[-1]["content"], observation)

    def test_user_can_interrupt_after_observation(self):
        observation = "<tool_response>partial investigation</tool_response>"
        prompt = (
            "[gMASK]<sop><|user|>inspect the repository"
            "<|assistant|><think></think>calling a tool"
            f"<|observation|>{observation}"
            "<|user|>stop that and answer me"
            "<|assistant|><think>"
        )

        _, messages, _ = SCORER_MODULE._parse_target_prompt(
            prompt, target_syntax="glm"
        )

        self.assertEqual(
            [m["role"] for m in messages],
            ["user", "assistant", "user", "user"],
        )
        self.assertEqual(messages[-2]["content"], observation)
        self.assertEqual(messages[-1]["content"], "stop that and answer me")

    def test_literal_observation_and_assistant_markers_in_history_are_data(self):
        assistant = (
            "<think>the source contains '<|observation|>' and "
            "'<|assistant|>' literals</think>still working"
        )
        prompt = (
            "[gMASK]<sop><|user|>inspect the parser"
            f"<|assistant|>{assistant}"
            "<|user|>continue"
            "<|assistant|><think>"
        )

        _, messages, _ = SCORER_MODULE._parse_target_prompt(
            prompt, target_syntax="glm"
        )

        self.assertEqual([m["role"] for m in messages],
                         ["user", "assistant", "user"])
        self.assertEqual(messages[1]["content"], assistant)

    def test_complete_historical_tool_call_is_structural(self):
        call = (
            "<tool_call>bash<arg_key>command</arg_key>"
            "<arg_value>printf hello</arg_value></tool_call>"
        )
        message = {
            "content": f"before {call} after",
            "target_start": 100,
        }
        message["target_end"] = 100 + len(message["content"])

        spans = SCORER_MODULE._message_structural_spans(
            message, "glm", message["target_start"], message["target_end"]
        )
        call_start = message["target_start"] + len("before ")

        self.assertIn((call_start, call_start + len(call)), spans)

    def test_interturn_system_reminder_is_pinned(self):
        prompt = (
            "[gMASK]<sop><|system|>initial"
            "<|user|>first<|assistant|><think></think>answer"
            "<|system|>reminder"
            "<|user|>second<|assistant|><think>"
        )

        system, messages, _ = SCORER_MODULE._parse_target_prompt(
            prompt, target_syntax="glm"
        )

        self.assertEqual(system, "initial")
        self.assertEqual(
            [m["role"] for m in messages],
            ["user", "assistant", "system", "user"],
        )
        self.assertTrue(messages[2]["pinned"])

    def test_malformed_tool_response_is_a_structure_error(self):
        prompt = (
            "[gMASK]<sop><|user|>read"
            "<|assistant|><think></think>call"
            "<|observation|><tool_response>missing close"
            "<|assistant|><think>"
        )
        with self.assertRaises(SCORER_MODULE.TargetPromptStructureError):
            SCORER_MODULE._parse_target_prompt(prompt, target_syntax="glm")

    def test_arbitrary_data_after_observation_is_a_structure_error(self):
        prompt = (
            "[gMASK]<sop><|user|>read"
            "<|assistant|><think></think>call"
            "<|observation|><tool_response>result</tool_response>garbage"
            "<|assistant|><think>"
        )
        with self.assertRaises(SCORER_MODULE.TargetPromptStructureError):
            SCORER_MODULE._parse_target_prompt(prompt, target_syntax="glm")


if __name__ == "__main__":
    unittest.main()
