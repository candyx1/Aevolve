"""Contract checks use a fake runner; Linux integration cases require a proven filter."""

import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from Aevolve.evaluation import programs_sandbox
from Aevolve.evaluation.programs import grade_program


def stdio(source="", output="3"):
    return {"kind": "stdio", "cases": [{"input": source, "output": output}]}


def function(args, expected, **fields):
    return {"kind": "callable", "function": "solve", "cases": [{"args": args, "result": expected}], **fields}


class ProgramContractTest(unittest.TestCase):
    def test_last_python_fence_and_stop_at_first_wrong_answer(self):
        runner = Mock(side_effect=[("executed", "1  2\n\n"), ("executed", "Yes")])
        spec = {
            "kind": "stdio",
            "cases": [
                {"input": "x", "output": "1\n2"},
                {"input": "y", "output": "YES"},
                {"input": "z", "output": "3"},
            ],
        }
        response = "First:\n```py\npass\n```\nFinal:\n```python\nprint(1, 2)\n```"
        self.assertEqual(
            grade_program(response, spec, runner=runner),
            {"correct": False, "reason": "wrong_answer", "passed": 1, "total": 3},
        )
        self.assertEqual(
            [call.args for call in runner.call_args_list],
            [
                ("print(1, 2)", {"kind": "stdio", "input": "x"}),
                ("print(1, 2)", {"kind": "stdio", "input": "y"}),
            ],
        )

    def test_typed_returns_and_no_expected_labels_in_worker_request(self):
        expected = {"value": [True, 1, "a\nb"], "limit": None}
        runner = Mock(return_value=("executed", '{"limit":null,"value":[true,1,"a\\nb"]}'))
        spec = function(["a\nb"], expected, positional_arguments=["payload"])
        code = "def solve(payload): pass"
        self.assertTrue(grade_program(code, spec, runner=runner)["correct"])
        runner.assert_called_once_with(
            code,
            {"kind": "callable", "function": "solve", "positional_arguments": ["payload"], "args": ["a\nb"]},
        )
        for wrong in (
            {"value": [1, 1, "a\nb"], "limit": None},
            {"value": [True, 1.0, "a\nb"], "limit": None},
        ):
            runner.return_value = "executed", json.dumps(wrong)
            self.assertEqual(grade_program(code, spec, runner=runner)["reason"], "wrong_answer")
        for output in ("NaN", "{", ""):
            runner.return_value = "executed", output
            self.assertEqual(grade_program(code, spec, runner=runner)["reason"], "invalid_json_return")

    def test_malformed_late_case_prevents_all_execution(self):
        runner = Mock(side_effect=AssertionError("Malformed request triggered execution"))
        invalid = [
            None,
            {},
            {"kind": "stdio", "cases": []},
            {"kind": "bash", "cases": [{}]},
            {"kind": "stdio", "cases": [{"input": "1", "output": "1"}, {"input": 2, "output": "2"}]},
            function([1], 1, positional_arguments=["x", "y"]),
            function([1, 1], 1, positional_arguments=["x", "x"]),
            function([1], float("nan")),
            {**function([], 1), "function": "not valid"},
        ]
        for item in invalid:
            self.assertEqual(grade_program("pass", item, runner=runner)["reason"], "invalid_spec")
        self.assertEqual(grade_program(" ", stdio(), runner=runner)["reason"], "missing")
        self.assertEqual(
            grade_program("x" * (128 * 1024 + 1), stdio(), runner=runner)["reason"], "code_limit"
        )
        runner.assert_not_called()

    def test_missing_and_unacknowledged_workers_fail_closed(self):
        with patch.object(programs_sandbox, "_WORKER", Path(__file__).with_name("missing.py")):
            self.assertEqual(grade_program("print(3)", stdio())["reason"], "sandbox_unavailable")
        with patch.object(subprocess, "Popen", side_effect=OSError("no worker")):
            self.assertEqual(grade_program("print(3)", stdio())["reason"], "sandbox_unavailable")
        with (
            patch.object(programs_sandbox.sys, "platform", "unsupported"),
            patch.object(subprocess, "Popen") as spawn,
        ):
            self.assertEqual(grade_program("print(3)", stdio())["reason"], "sandbox_unavailable")
            spawn.assert_not_called()

    def test_external_service_error_does_not_pass(self):
        for fail in (Mock(side_effect=OSError("offline")), Mock(return_value=("unexpected", ""))):
            actual = grade_program("pass", stdio(), runner=fail)
            self.assertEqual(
                actual, {"correct": False, "reason": "sandbox_unavailable", "passed": 0, "total": 1}
            )


class IsolatedProgramTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        proof = grade_program("print(3)", stdio())
        if proof["reason"] == "sandbox_unavailable":
            raise unittest.SkipTest("Linux memfd/libseccomp isolation unavailable")
        if not proof["correct"]:
            raise AssertionError(proof)

    def test_real_stdin_and_case_reset(self):
        spec = {
            "kind": "stdio",
            "cases": [{"input": "2 3\n", "output": "5"}, {"input": "-1 8", "output": "7"}],
        }
        code = "from math import prod\nprint(sum(map(int,input().split())))"
        self.assertEqual(
            grade_program(code, spec), {"correct": True, "reason": "passed", "passed": 2, "total": 2}
        )
        self.assertEqual(grade_program("print(5.0)", spec)["reason"], "wrong_answer")

    def test_real_callable_and_exact_interface(self):
        spec = function([1, 2], 3, positional_arguments=["a", "b"])
        spec["cases"].append({"args": [5, -7], "result": -2})
        self.assertTrue(grade_program("def solve(a, b):\n print(a); return a+b", spec)["correct"])
        self.assertEqual(grade_program("def solve(a, c): return a+c", spec)["reason"], "invalid_interface")
        self.assertEqual(
            grade_program("class Solution:\n def solve(self,a,b): return a+b", spec)["reason"],
            "invalid_interface",
        )
        self.assertTrue(grade_program("def solve(): return []", function([], []))["correct"])
        self.assertEqual(
            grade_program("def solve(x): return 1", function([3], True))["reason"], "wrong_answer"
        )
        self.assertTrue(grade_program("def solve(x): return x", function(["x\ny"], "x\ny"))["correct"])

    def test_real_worker_exceptions_and_output_bounds(self):
        self.assertEqual(grade_program("def invalid(", stdio())["reason"], "syntax_error")
        self.assertEqual(grade_program("raise ValueError", stdio())["reason"], "runtime_error")
        self.assertEqual(
            grade_program("def solve(): return {1,2}", function([], []))["reason"], "invalid_json_return"
        )
        self.assertEqual(grade_program("print('a' * 300000)", stdio())["reason"], "output_limit")
        with patch.object(programs_sandbox, "_WALL_SECONDS", 0.5):
            self.assertEqual(grade_program("while True: pass", stdio())["reason"], "timeout")

    def test_real_worker_denies_host_files_network_and_child_processes(self):
        code = """import os, socket
for operation in (lambda: open(os.devnull), socket.socket, os.fork):
    try:
        operation()
    except PermissionError:
        print("denied")
    else:
        raise AssertionError("A restricted operation was allowed")
"""
        self.assertTrue(grade_program(code, stdio(output="denied denied denied"))["correct"])


if __name__ == "__main__":
    unittest.main()
