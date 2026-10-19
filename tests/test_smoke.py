"""Keep the Day 1 package skeleton importable."""

from importlib import import_module


def test_package_imports() -> None:
    """Import every package without requiring model or application code."""
    for name in (
        "shared",
        "shared.contracts",
        "services",
        "services.agent",
        "services.perception",
        "services.policy",
        "research",
    ):
        import_module(name)
