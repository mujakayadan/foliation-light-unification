"""CLI entry point for Foliation Light Unification & Self-Supervised Discovery."""

from foliation_light_unification import (
    verify_paper1,
    verify_paper2,
    world_model_discovery,
)


def main() -> None:
    """Run Paper 1/2 verifications and the self-supervised discovery demo."""
    verify_paper1.main()
    verify_paper2.main()
    world_model_discovery.run_discovery_demo()


if __name__ == "__main__":
    main()
