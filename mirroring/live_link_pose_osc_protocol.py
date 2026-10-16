from __future__ import annotations
from pythonosc.udp_client import SimpleUDPClient
from live_link_subjects import POSE_ADDRESS_PREFIX
from pose_solver import BoneTransform

class LiveLinkPoseOSCEncoder:
    # subject has no default on purpose: every lane names its own Live Link subject
    # (live_link_subjects.py), so a sender that forgets cannot land on another lane's.
    def __init__(self, subject: str, ip: str = "127.0.0.1", port: int = 9001) -> None:
        self.client = SimpleUDPClient(ip, port)
        self.address = POSE_ADDRESS_PREFIX + subject

    def send(self, bone_transforms: list[BoneTransform], present: bool = True) -> None:
        args = [1.0 if present else 0.0]

        for bone in bone_transforms:
            # 3 position floats
            args.extend([bone.position["x"], bone.position["y"], bone.position["z"]])
            # 4 rotation floats
            args.extend([bone.rotation["x"], bone.rotation["y"], bone.rotation["z"], bone.rotation["w"]])

        self.client.send_message(self.address, args)
