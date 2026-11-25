#!/usr/bin/env python3
"""Dialogue layer for task NPCs.

UE provides the NPC bodies and positions. This module provides the task-level
conversation policy used by agents after they reach an NPC.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class ScriptedNpcDialogue:
    """Small deterministic dialogue policy for task runs.

    This is intentionally a separate object from the agent loop so it can later
    be replaced by an LLM-backed NPC policy without changing movement code.
    """

    def __init__(self, task: Dict[str, Any]):
        self.task = task
        self.npcs = {}
        for npc in task.get("npc_setup", []):
            aliases = [
                npc.get("alias"),
                npc.get("spawn_point"),
                npc.get("name"),
                npc.get("role"),
            ]
            for name in aliases:
                if name:
                    self.npcs[str(name)] = dict(npc)

    def ask(self, npc_name: str, question: Optional[str] = None) -> Dict[str, Any]:
        npc = self.npcs.get(npc_name, {})
        alias = npc.get("alias")
        role = npc.get("role")
        knowledge = npc.get("knowledge")

        dialogue = npc.get("dialogue")
        if isinstance(dialogue, dict) and dialogue.get("on_interact"):
            answer = str(dialogue["on_interact"])
        elif isinstance(npc.get("dialogue_lines"), list):
            answer = self._answer_from_dialogue_lines(npc["dialogue_lines"])
        else:
            answer = "I have no further information."

        return {
            "npc": npc_name,
            "alias": alias,
            "role": role,
            "knowledge": knowledge,
            "question": question,
            "answer": answer,
        }

    def _answer_from_dialogue_lines(self, dialogue_lines: Any) -> str:
        for line in dialogue_lines:
            if not isinstance(line, dict):
                continue
            if line.get("trigger") in {None, "", "default"} and line.get("text"):
                return str(line["text"])
        for line in dialogue_lines:
            if isinstance(line, dict) and line.get("text"):
                return str(line["text"])
        return "I have no further information."

