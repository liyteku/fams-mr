"""Zone leases: mutual exclusion over shared table regions.

A lease is held by a task-graph node (not an arm), so both participants of a
handover can work inside the zone together. Multi-zone requests are granted
all-or-nothing in a fixed global order, which rules out lock-order
deadlocks. Leases expire unless renewed, so a crashed holder cannot block a
zone forever.
"""

from __future__ import annotations


class ZoneLeases:
    def __init__(self, zones: list[str], default_ttl: float = 5.0, areas=()):
        """`areas`: zones nobody holds (the open table's regions, Zone.area):
        asking for one is granted and holds nothing."""
        self._areas = frozenset(areas)
        self._holder: dict[str, str | None] = {z: None for z in sorted(zones)}
        self._expires: dict[str, float] = {z: 0.0 for z in self._holder}
        self.default_ttl = default_ttl

    def zones(self) -> list[str]:
        return list(self._holder)

    def holder(self, zone: str) -> str | None:
        """Who holds the zone; None for a zone nobody can hold (a region of
        the open table, Zone.area) as for a free one."""
        return self._holder.get(zone)

    def held_by(self, holder: str) -> list[str]:
        return [z for z, h in self._holder.items() if h == holder]

    def try_acquire(self, zones: list[str], holder: str, now: float,
                    ttl: float | None = None) -> bool:
        zones = sorted(set(zones) - self._areas)
        for z in zones:
            if z not in self._holder:
                raise KeyError(f"unknown zone {z!r}")
            if self._holder[z] not in (None, holder):
                return False
        until = now + (ttl or self.default_ttl)
        for z in zones:
            self._holder[z] = holder
            self._expires[z] = until
        return True

    def renew(self, holder: str, now: float, ttl: float | None = None) -> None:
        for z in self.held_by(holder):
            self._expires[z] = now + (ttl or self.default_ttl)

    def release(self, holder: str, zones: list[str] | None = None) -> list[str]:
        released = []
        for z in zones if zones is not None else self.held_by(holder):
            if self._holder.get(z) == holder:
                self._holder[z] = None
                released.append(z)
        return released

    def expire(self, now: float) -> list[tuple[str, str]]:
        expired = []
        for z, h in self._holder.items():
            if h is not None and now > self._expires[z]:
                expired.append((z, h))
                self._holder[z] = None
        return expired
