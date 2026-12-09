"""CLI entry point for Foliation Light Unification & Self-Supervised Discovery."""

from foliation_light_unification import (
    verify_5d_sfed,
    verify_11d_unification,
    world_model_discovery,
)


def main() -> None:
    """Run 5D-SFED, 11D unification, and self-supervised discovery suites."""
    verify_5d_sfed.main()
    verify_11d_unification.main()
    world_model_discovery.run_discovery_demo()


if __name__ == "__main__":
    main()
