"""Cloud deployment registry (F8): versioned deployments per station.

Each station has its own revision history, kept like the edge's own deployments
(``<data_dir>/stations/<station>/deployments``), with the same deploy, rollback and
history rules. Its edge PC pulls the active revision. Stored on the cloud server's disk
for now (keep the data folder on a persistent volume).
"""

import threading
from pathlib import Path
from typing import Any

from app.core.names import check_safe_name, is_safe_name
from app.platform.deployments import DeploymentStore
from app.platform.registry import Registry


class StationDeployments:
    def __init__(self, root: Path, registry: Registry) -> None:
        self.root = root
        self.registry = registry
        self._stores: dict[str, DeploymentStore] = {}
        self._lock = threading.Lock()

    def store(self, station_id: str) -> DeploymentStore:
        check_safe_name(station_id)
        with self._lock:
            store = self._stores.get(station_id)
            if store is None:
                store = DeploymentStore(self.root / station_id / "deployments", self.registry,
                                        station_id=station_id)
                self._stores[station_id] = store
            return store

    def has(self, station_id: str) -> bool:
        return is_safe_name(station_id) and (self.root / station_id / "deployments").is_dir()

    def stations(self) -> list[dict[str, Any]]:
        """Stations with deployments: id and active revision (None when none is active)."""
        if not self.root.is_dir():
            return []
        out = []
        for path in sorted(self.root.iterdir()):
            if path.is_dir() and is_safe_name(path.name) and (path / "deployments").is_dir():
                active = self.store(path.name).active()
                out.append({"station_id": path.name,
                            "active_revision": active.revision if active else None,
                            "graph_name": active.graph.name if active else None})
        return out
