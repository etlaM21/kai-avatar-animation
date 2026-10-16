"""
live_link - what both motion lanes send to Unreal, shared by both.

    subjects.py   the Live Link subject names, one set per lane
    pose_osc.py   the 60-bone pose over OSC (UDP 9001) -> the MediaPipeLiveLink plugin
    face.py       Epic's Live Link Face packet (UDP 11111): blendshapes + head curves

Knows nothing about either lane: the live lane (mirroring/conductor.py) and the
generated-motion lane (remote_kimodo_service/player.py) both import from here.
"""
