"""A CLI config key must never replace the immutable author request key."""

import tempfile
import unittest
from pathlib import Path

from Aevolve.authoring.transport import author
from Aevolve.core.io import read, stable_hash


class AuthorOverrideTest(unittest.TestCase):
    def test_override_commits_original_request_and_cached_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli = root / "fake-codex"
            cli.write_text("""#!/usr/bin/env python3
import json, pathlib, sys
sys.stdin.read()
answer = pathlib.Path(sys.argv[sys.argv.index('--output-last-message')+1])
answer.write_text(json.dumps({'result':'persisted'}))
print(json.dumps({'type':'thread.started','thread_id':'test-session'}))
print(json.dumps({'type':'turn.completed'}))
""")
            cli.chmod(0o700)
            schema = dict(
                type="object",
                properties={"result": dict(type="string")},
                required=["result"],
                additionalProperties=False,
            )
            cfg = dict(
                mode="codex", executable=str(cli), timeout_seconds=10, cli_overrides={"features.apps": False}
            )
            key = "original-request-identity"
            result = author(root / "mailbox", key, "test", schema, cfg, thread_key="skill")
            self.assertEqual(result, {"result": "persisted"})
            reply = root / "mailbox/replies" / (stable_hash(key) + ".json")
            self.assertEqual(read(reply)["value"], result)
            self.assertFalse((root / "mailbox/requests" / (stable_hash("features.apps") + ".json")).exists())
            cli.unlink()  # Cached replay must not execute the CLI again.
            self.assertEqual(author(root / "mailbox", key, "test", schema, cfg, thread_key="skill"), result)


if __name__ == "__main__":
    unittest.main()
