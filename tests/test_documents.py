"""Checks on the committed results and documents."""
from fraudval import config as C
from fraudval import data as D
from fraudval import report as R


def test_documents_match_saved_results():
    """README and report must be exactly what the committed result files generate."""
    v, _, _ = R.values()
    for src, dst in R.TARGETS.items():
        assert (C.ROOT / dst).read_text() == R.render((C.ROOT / "docs/templates" / src).read_text(), v)


def test_protocol_and_config_unchanged_since_first_test_access():
    first = D.load_json("test_access_log.json")[0]
    assert first["protocol_sha256"] == D.sha256(C.ROOT / "docs" / "PROTOCOL.md")
    assert first["config_sha256"] == D.sha256(C.ROOT / "fraudval" / "config.py")
