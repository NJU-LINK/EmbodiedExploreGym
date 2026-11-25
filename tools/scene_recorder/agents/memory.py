"""Lightweight map memory for scene_recorder LLM agents."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import math
from typing import Any, Iterable


def _xy(values: Iterable[float]) -> tuple[float, float]:
    seq = list(values)
    if len(seq) < 2:
        return 0.0, 0.0
    return float(seq[0]), float(seq[1])


@dataclass
class MemoryPoint:
    name: str
    location: list[float]
    rotation: list[float] = field(default_factory=list)
    source: str = "memory"
    note: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


@dataclass
class RegionVisit:
    key: str
    center_xy: list[float]
    visit_count: int = 0
    last_pose: list[float] = field(default_factory=list)
    last_seen: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    observations: list[str] = field(default_factory=list)


@dataclass
class RouteNode:
    id: str
    pose: list[float]
    kind: str = "anchor"
    label: str = ""


@dataclass
class RouteEdge:
    source: str
    target: str


class MapMemory:
    """Stores task-visible points plus explored 2m regions."""

    def __init__(self, region_radius_cm: float = 200.0):
        self.region_radius_cm = max(float(region_radius_cm), 1.0)
        self.route_anchor_duplicate_radius_cm = 80.0
        self.points: dict[str, MemoryPoint] = {}
        self.regions: dict[str, RegionVisit] = {}
        self.blocked_edges: list[dict[str, Any]] = []
        self.observations: list[dict[str, Any]] = []
        self.npc_interactions: list[dict[str, Any]] = []
        self.current_pose: list[float] = []
        self.route_nodes: dict[str, RouteNode] = {}
        self.route_edges: list[RouteEdge] = []
        self.current_route_node: str | None = None
        self.last_stable_route_node: str | None = None
        self._route_node_index = 0

    def add_point(
        self,
        name: str,
        location: Iterable[float],
        rotation: Iterable[float] | None = None,
        *,
        source: str = "memory",
        note: str = "",
    ) -> MemoryPoint:
        point = MemoryPoint(
            name=str(name),
            location=[float(v) for v in list(location)[:3]],
            rotation=[float(v) for v in list(rotation or [])[:3]],
            source=source,
            note=note,
        )
        self.points[point.name] = point
        return point

    def get_point(self, name: str) -> MemoryPoint | None:
        if name in self.points:
            return self.points[name]
        query = name.lower()
        for key, point in self.points.items():
            if query in key.lower() or key.lower() in query:
                return point
        return None

    def update_pose(self, pose: Iterable[float]) -> RegionVisit:
        self.current_pose = [float(v) for v in list(pose)]
        key = self.region_key(self.current_pose)
        x, y = _xy(self.current_pose)
        if key not in self.regions:
            self.regions[key] = RegionVisit(key=key, center_xy=[x, y])
        region = self.regions[key]
        region.visit_count += 1
        region.last_pose = self.current_pose[:]
        region.last_seen = datetime.now().isoformat(timespec="seconds")
        return region

    def region_key(self, pose: Iterable[float]) -> str:
        x, y = _xy(pose)
        return f"{round(x / self.region_radius_cm)}:{round(y / self.region_radius_cm)}"

    def record_blocked(self, before: Iterable[float], after: Iterable[float], action: str, moved_cm: float) -> None:
        before_pose = [float(v) for v in list(before)[:6]]
        after_pose = [float(v) for v in list(after)[:6]]
        self.blocked_edges.append(
            {
                "time": datetime.now().isoformat(timespec="seconds"),
                "from_region": self.region_key(before),
                "to_region": self.region_key(after),
                "action": action,
                "moved_cm": round(float(moved_cm), 2),
                "before_pose": before_pose,
                "after_pose": after_pose,
            }
        )

    def record_observation(self, query: str, output: str, pose: Iterable[float]) -> None:
        region = self.update_pose(pose)
        text = str(output).replace("\n", " ")[:240]
        self.observations.append(
            {
                "time": datetime.now().isoformat(timespec="seconds"),
                "region": region.key,
                "query": query,
                "summary": text,
            }
        )
        region.observations.append(text)
        region.observations[:] = region.observations[-5:]

    def record_npc_interaction(self, alias: str, message: str, answer: str, pose: Iterable[float]) -> None:
        self.npc_interactions.append(
            {
                "time": datetime.now().isoformat(timespec="seconds"),
                "region": self.region_key(pose),
                "alias": alias,
                "message": message,
                "answer": answer,
            }
        )

    def record_route_anchor(
        self,
        pose: Iterable[float],
        *,
        kind: str = "anchor",
        label: str = "",
        stable: bool = True,
    ) -> RouteNode:
        values = [float(v) for v in list(pose)[:6]]
        if len(values) < 3:
            values = self.current_pose[:]
        previous_node = self.route_nodes.get(self.current_route_node or "")
        if previous_node and self._dist2d(previous_node.pose, values) <= self.route_anchor_duplicate_radius_cm:
            self.current_route_node = previous_node.id
            if stable:
                self.last_stable_route_node = previous_node.id
            return previous_node
        self._route_node_index += 1
        prefix = str(kind or "anchor").replace(" ", "_")
        node_id = f"{prefix}_{self._route_node_index:03d}"
        node = RouteNode(id=node_id, pose=values, kind=str(kind or "anchor"), label=str(label or ""))
        previous = self.current_route_node
        self.route_nodes[node.id] = node
        if previous and previous != node.id:
            self.route_edges.append(RouteEdge(source=previous, target=node.id))
        self.current_route_node = node.id
        if stable:
            self.last_stable_route_node = node.id
        self.add_point(node.id, node.pose[:3], node.pose[3:6], source="route_anchor", note=node.label or node.kind)
        return node

    def get_route_node(self, node_id: str | None = None) -> RouteNode | None:
        if node_id:
            if node_id in self.route_nodes:
                return self.route_nodes[node_id]
            query = node_id.lower()
            for key, node in self.route_nodes.items():
                if query in key.lower() or query in node.label.lower() or node.label.lower() in query:
                    return node
            return None
        if self.last_stable_route_node:
            return self.route_nodes.get(self.last_stable_route_node)
        if self.current_route_node:
            return self.route_nodes.get(self.current_route_node)
        return None

    def set_current_route_node(self, node_id: str) -> None:
        if node_id in self.route_nodes:
            self.current_route_node = node_id
            self.last_stable_route_node = node_id

    def route_summary(self, limit: int = 6) -> str:
        if not self.route_nodes:
            return "RouteMemory: no reliable anchors."
        nodes = list(self.route_nodes.values())[-limit:]
        items = []
        for node in nodes:
            label = f"/{node.label}" if node.label else ""
            items.append(f"{node.id}({node.kind}{label})")
        current = self.current_route_node or "None"
        stable = self.last_stable_route_node or "None"
        return (
            f"RouteMemory: anchors={len(self.route_nodes)}, edges={len(self.route_edges)}, "
            f"current={current}, last_stable={stable}; recent: " + ", ".join(items)
        )

    def summary(self) -> str:
        lines = [
            f"Recorded {len(self.points)} map points and {len(self.regions)} explored regions (approximately 2 m radius each).",
        ]
        if self.current_pose:
            lines.append(f"Current region: {self.region_key(self.current_pose)}; position: {self._fmt_pose(self.current_pose)}.")
        if self.points:
            names = list(self.points)[:12]
            suffix = " ..." if len(self.points) > len(names) else ""
            lines.append("Available points: " + ", ".join(names) + suffix)
        if self.blocked_edges:
            recent = self.blocked_edges[-3:]
            lines.append("Recent blockages: " + "; ".join(f"{e['action']}@{e['from_region']} moved={e['moved_cm']}cm" for e in recent))
        if self.observations:
            lines.append("Recent observations: " + " | ".join(item["summary"] for item in self.observations[-3:]))
        if self.npc_interactions:
            lines.append("Recent dialogue/report recipients: " + ", ".join(item["alias"] for item in self.npc_interactions[-5:]))
        lines.append(self.route_summary())
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_radius_cm": self.region_radius_cm,
            "points": {name: asdict(point) for name, point in self.points.items()},
            "regions": {key: asdict(region) for key, region in self.regions.items()},
            "blocked_edges": self.blocked_edges,
            "observations": self.observations,
            "npc_interactions": self.npc_interactions,
            "current_pose": self.current_pose,
            "route_memory": {
                "nodes": {node_id: asdict(node) for node_id, node in self.route_nodes.items()},
                "edges": [asdict(edge) for edge in self.route_edges],
                "current_node": self.current_route_node,
                "last_stable_node": self.last_stable_route_node,
            },
        }

    @staticmethod
    def _fmt_pose(pose: Iterable[float]) -> str:
        values = list(pose)
        return "[" + ", ".join(f"{float(v):.1f}" for v in values[:3]) + "]"

    @staticmethod
    def _dist2d(a: Iterable[float], b: Iterable[float]) -> float:
        ax, ay = _xy(a)
        bx, by = _xy(b)
        return math.hypot(ax - bx, ay - by)
