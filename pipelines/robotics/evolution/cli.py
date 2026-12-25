"""Compatibility entry point for the NAT Meta Harness CLI."""

from deep_researcher_agent.agents.meta_harness import cli as _cli

main = _cli.main
providers = _cli.providers


def __getattr__(name: str):
    return getattr(_cli, name)


if __name__ == "__main__":
    raise SystemExit(main())
