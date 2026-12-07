"""Smoke tests for the CLI entry point."""

from pytest import CaptureFixture

from foliation_light_unification.main import main


def test_main_runs_all_verifications(capsys: CaptureFixture[str]) -> None:
    """CLI entry point runs Paper 1, Paper 2, and discovery suites."""
    main()

    captured = capsys.readouterr()
    assert "ALL VERIFICATIONS PASSED." in captured.out
    assert "ALL PAPER 2 VERIFICATIONS PASSED." in captured.out
