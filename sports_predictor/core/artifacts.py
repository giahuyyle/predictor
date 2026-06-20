from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Artifact:
    key: str
    path: Path
    media_type: str
    description: str


@dataclass(frozen=True)
class ExportManifest:
    domain: str
    artifacts: tuple[Artifact, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        return {
            "domain": self.domain,
            "artifacts": [
                {
                    "key": artifact.key,
                    "path": str(artifact.path),
                    "media_type": artifact.media_type,
                    "description": artifact.description,
                }
                for artifact in self.artifacts
            ],
        }
