"""The hand-written planners on fixed seeds do what they did
(maroc/eval/fingerprint.py, tests/data/fingerprint.json)."""

import json

from maroc.eval.fingerprint import FILE, differences, fingerprint


def test_the_hand_written_planners_do_what_they_did():
    """After a change meant to move these, record them again with
    `python -m maroc.eval.fingerprint --write` and say in the commit what
    moved."""
    assert differences(json.loads(FILE.read_text(encoding="utf-8")), fingerprint()) == []
