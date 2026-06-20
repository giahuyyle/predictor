"""Extensible sports prediction platform.

Domain implementations live under ``sports_predictor.domains``. The current
production domain is football World Cup 2026; NBA, EPL, and other sports can
be added as sibling domains without changing the shared app/API layer.
"""

from .core.registry import DomainSpec, get_domain, list_domains

__all__ = ["DomainSpec", "get_domain", "list_domains"]
