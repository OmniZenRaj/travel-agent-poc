"""The mint_token.py command line: --list prints the seed workers, and a worker id or --list is
needed, never both. The token path is not tested here; it needs AUTH_TOKEN_SECRET."""

import json
import sys

import pytest

import mint_token
from seed import WORKERS


def run(monkeypatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["mint_token.py", *args])
    return mint_token.main()


def test_list_prints_every_seed_worker_as_json(monkeypatch, capsys):
    assert run(monkeypatch, "--list") == 0

    listed = json.loads(capsys.readouterr().out)
    expected = [
        {"worker_id": w.worker_id, "name": w.name, "job_title": w.job_title}
        for w in sorted(WORKERS.values(), key=lambda w: w.worker_id)
    ]
    assert listed == expected
    assert len(listed) == len(WORKERS) > 0


def test_a_worker_id_and_list_together_is_an_error(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_:
        run(monkeypatch, "W-1000", "--list")

    assert exit_.value.code == 2
    assert "--list" in capsys.readouterr().err


def test_neither_is_an_error(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_:
        run(monkeypatch)

    assert exit_.value.code == 2
    assert "worker_id" in capsys.readouterr().err
