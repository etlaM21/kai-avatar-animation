"""
The Live Link subject names, one set per lane. The MediaPipeLiveLink plugin repeats
the two pose names (KnownSubjectNames in MediaPipeLiveLinkSource.cpp) so they show up in
Unreal before the first packet; change both together.

Each lane streams to its own subjects on the same ports, so both lanes can send at the
same time without overwriting each other; Unreal picks or mixes the subjects (decided
2026-10-16, see CLAUDE.md, "Live Link subjects per lane"):

    pose: OSC address POSE_ADDRESS_PREFIX + subject on UDP 9001. The MediaPipeLiveLink
          plugin takes the subject name from the address, so a new lane needs no
          plugin change.
    face: Epic's Live Link Face packet on UDP 11111, the subject name inside each
          packet; Epic's source makes one subject per name.
"""
from __future__ import annotations

from dataclasses import dataclass

# Must match the prefix MediaPipeLiveLinkSource.cpp accepts.
POSE_ADDRESS_PREFIX = "/kai/pose/"


@dataclass(frozen=True)
class LaneSubjects:
    pose: str

    @property
    def pose_address(self) -> str:
        return POSE_ADDRESS_PREFIX + self.pose

    @property
    def face(self) -> str:
        return self.pose + "_Face"


LIVE_TRACKING = LaneSubjects(pose="Kai_LiveTracking")    # webcam lane (mirroring/conductor.py)
PROCEDURAL_GEN = LaneSubjects(pose="Kai_ProceduralGen")  # generated-motion lane (remote_kimodo_service/player.py)
