"""Tests for pollux_sync smart refresh."""

from pollux_sync import leagues_for_scope


def test_leagues_for_scope_cdm():
    assert leagues_for_scope("cdm") == ["INT-World Cup"]


def test_leagues_for_scope_club_league():
    assert leagues_for_scope("clubs", "ENG-Premier League") == ["ENG-Premier League"]


def test_leagues_for_scope_all_default():
    leagues = leagues_for_scope("all")
    assert "INT-World Cup" in leagues
    assert len(leagues) >= 4
