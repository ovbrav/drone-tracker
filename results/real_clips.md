# Real clips

No per-frame labels exist for these clips, so the checks are: drones actually in the shot (counted by eye)
vs. track IDs handed out (ideal: equal), and the share of frames each real drone was tracked in.
Tracker: ByteTrack (drone-tuned). FPS = detector + tracker, single frames, CPU of the machine below.

| Clip | Section | Detector input | Drones in shot | Track IDs | Frames tracked | Tracking FPS | Note |
|---|---|---|---|---|---|---|---|
| makerfaire | whole clip | 640px | 1 | 1 | 100% | 33 | one drone in a cloudy sky, handheld camera following it |
| magiclab24 | 89-107 s | 1280px | 4 | 4 | 98% | 13 | four small drones indoors, one shot, slow pan |
| magiclab24 | 89-107 s | 640px | 4 | 0 | 0% | 40 | same shot at the detector's default input size |
| hawk_drone | whole clip | 640px | 0 | 0 | n/a | 44 | no drone in view (filmed from one); a hawk attacks the camera |
