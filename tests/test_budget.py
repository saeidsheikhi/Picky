"""The budget guard of the paid-call client: reservations before a call, kept when the outcome is unknown."""
import pytest

from rag_audit.providers import nano, reserve, settle


def test_reservations_cannot_exceed_the_cap(tmp_path):
    db = tmp_path / "budget.sqlite"
    first = reserve("model", nano("0.6"), db, "1")
    with pytest.raises(RuntimeError):
        reserve("model", nano("0.5"), db, "1")          # 0.6 reserved + 0.5 > cap 1


def test_settling_releases_the_unused_part_and_an_unknown_outcome_keeps_the_reservation(tmp_path):
    db = tmp_path / "budget.sqlite"
    first = reserve("model", nano("0.6"), db, "1")
    settle(first, "0.2", db)                              # the call reported a cost of 0.2
    second = reserve("model", nano("0.7"), db, "1")       # 0.2 + 0.7 <= 1
    settle(second, None, db)                              # outcome unknown: the reservation of 0.7 stays accounted
    with pytest.raises(RuntimeError):
        reserve("model", nano("0.2"), db, "1")


def test_negative_amounts_are_refused(tmp_path):
    with pytest.raises(RuntimeError):
        reserve("model", -1, tmp_path / "budget.sqlite", "1")
