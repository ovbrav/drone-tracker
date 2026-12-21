# Drone Tracker

A mini counter-drone console. It runs my [drone-detection model](https://github.com/ovbrav/drone-detector) on video,
follows every drone from frame to frame with its own ID, draws its flight path, estimates speed and heading, and
raises alerts when a drone enters or hangs around a restricted zone.

![Console: four drones tracked with stable IDs; one flies into a restricted zone and triggers an alert](docs/demo.gif)

*Four small drones, four stable IDs for the whole 18-second shot. D-01 descends into the restricted zone around the
person, which sets off a breach alert. Sped up 1.5x. Video: "MagicLab – 24 Drone Flight", Marco Tempest, CC BY 3.0.*

## Results at a glance

**ID stability on 12 test videos with exact ground truth** (3,600 frames, 42 drones; how I made them is [below](#measuring-id-stability)):

| Tracker (detector at 1280 px) | IDF1 (right ID on the right drone) | ID switches | IDs per real drone (ideal 1.0) |
|---|---|---|---|
| ByteTrack, default settings | 58.0% | 72 | 2.62 |
| BoT-SORT, default settings | 59.0% | 69 | 2.52 |
| **ByteTrack, tuned for small drones (shipped)** | **71.0%** | **19** | **1.33** |

Tuning cut ID switches by 74%. The settings were picked on a *separate* set of tuning videos, so these test numbers
aren't tuned on. Full table, including 640 px and MOTA: [results/benchmark.md](results/benchmark.md).

**On real footage** ([results/real_clips.md](results/real_clips.md)):

| Clip | Drones in shot | Track IDs given | Frames tracked |
|---|---|---|---|
| One drone against clouds, handheld camera (19 s) | 1 | 1 | 100% |
| Four small drones indoors (18 s, 1280 px input) | 4 | 4 | 98% |
| Same shot at the default 640 px input | 4 | 0 | 0% |
| No drone, a hawk attacks the camera (36 s) | 0 | **0 false tracks** | n/a |

**Speed** (detector + tracker per frame, 4-core cloud CPU, no GPU):

| Detector input | Detector | Tracker + analytics | Tracking FPS |
|---|---|---|---|
| 640 px | 23-30 ms | under 1.5 ms | 33-44 |
| 1280 px (small-drone mode) | 73-80 ms | under 1.5 ms | 13 |

The tracker itself costs well under 1.5 ms per frame; the detector is ~95% of the time. The same model runs at
222 FPS as Core ML on an Apple M5 Max (see the [drone-detector speed table](https://github.com/ovbrav/drone-detector)).

## What the console shows

- **Reticle and label per drone**: ID (D-01, D-02, … in the order they were confirmed), estimated speed, heading
  (compass bearing on screen: 000° = up), or HOVER when it is barely moving.
- **Flight trail** (last 4 s) and a **velocity arrow** showing where the drone will be in half a second.
- **Zones**: polygons you draw in a JSON file. *Restricted* zones raise an ALERT, *warning* zones a WARNING.
- **Threat status**: CLEAR → TRACKING → WARNING → ALERT, with a red banner on a breach.
- **Track table, mini track plot (last 10 s) and event log**: NEW, LOST, ENTER, EXIT, LOITER (in a zone longer than
  N seconds), APPROACH (drone's apparent size growing fast, i.e. flying at the camera).
- Everything is also written as data: `events.jsonl` (alerts), `tracks.csv` (every box, ID, speed, heading per frame),
  and `summary.json` (FPS, counts).

![One drone against clouds](docs/demo-sky.gif)

*Handheld camera following one drone: one ID for the whole clip. Video: Paul M. Budd, CC BY-SA 3.0 (this GIF is CC BY-SA 3.0).*

## How it works

```
video frame ──► detector (YOLO26n, fine-tuned on drones) ──► boxes + confidence
            ──► tracker (ByteTrack, Kalman filter + two-stage matching) ──► boxes + IDs
            ──► analytics: speed, heading, zone membership, alerts ──► console renderer + logs
```

1. **Detect.** The [drone-detector](https://github.com/ovbrav/drone-detector) v2 model (95% precision / 90% recall on
   its test set). For tiny, far-away drones the frame can be fed in at 1280 px instead of 640: the four indoor drones
   above are invisible to the model at 640 and all found at 1280, at about 3x the cost.
2. **Track.** [ByteTrack](https://arxiv.org/abs/2110.06864) predicts where each drone should be next (Kalman filter)
   and matches new boxes to tracks. Confident boxes are matched first, then weak ones are used only to keep existing
   tracks alive, which is what stops a drone from getting a new ID every time the detector wobbles.
3. **Analyze.** Speed and heading come from a least-squares fit over the last 0.6 s of positions, which smooths out
   box jitter. Zone alerts need the drone to stay inside (or outside) for 0.4 s before firing, so a drone hovering on
   the edge doesn't flood the log. Tracks must be seen 5 times before they're announced.
4. **Render.** OpenCV for shapes, Pillow for text.

**About the m/s numbers.** One camera can't measure distance, so real speed is a rough estimate: the tool assumes a
drone is 0.35 m wide (about a DJI Phantom) and uses its box width as a ruler. It's labelled "est." everywhere.
Pixels per second and heading are exact; m/s is only as good as that assumption (`--drone-span` to change it).

## Measuring ID stability

The hard part of tracking is keeping IDs straight, and you can't measure that without knowing the true ID of every
drone in every frame. Real drone videos with that labelling are rare, so I built a generator
([dronetrack/synth.py](dronetrack/synth.py)):

- real drones cut out of the demo clips (13 sprites, 14 to 44 px wide) flown over real sky backgrounds,
- random smooth flight paths up to 140 px/s, with two drones forced to cross paths in half the videos
  (where trackers swap IDs),
- a still or panning camera with jitter, sensor noise and JPEG compression.

Because the generator places every drone, it knows the true box and ID in every frame. Scores
([dronetrack/mot.py](dronetrack/mot.py)) are the standard multi-object-tracking ones:

- **IDF1**: share of boxes carrying the *right* ID after the best one-to-one pairing of real drones to track IDs.
  The main "ID stability" number.
- **ID switches**: times a drone's ID changed. **IDs per drone**: how many IDs each real drone got (ideal 1.0).
- **MOTA**: one number combining misses, false alarms and ID switches.

The tuned settings came from a 48-setting grid scored on 12 *other* random videos. The biggest wins: letting weak
detections (confidence 0.15+) match existing tracks, and loosening the overlap needed to match a box to a track,
since a small drone's predicted box often barely overlaps where it really is after a missed frame or a sharp turn.

## What doesn't work yet

- **Recall is the ceiling.** On the synthetic test the tracker only finds 63% of drone boxes, because the detector
  misses many of the smallest ones. Better tracking can't recover a drone the detector never sees.
- **Drones seen from above against forest and fields: 0% found.** The detector was trained almost entirely on drones
  against sky. The fix is training data, e.g. from my [synthetic drone data pipeline](https://github.com/ovbrav/drone-synth).
- **Zones are in screen space.** If the camera pans, the zone moves with it. A fixed-camera install is fine; a
  moving camera would need the zone pinned to the scene.
- **Speed is an estimate** (see above), and on a camera that follows the drone, screen speed says little about real speed.
- **Scene cuts** in edited videos end every track, so edited clips give more IDs than drones. Live feeds don't have cuts.

## Try it

```bash
git clone https://github.com/ovbrav/drone-tracker && cd drone-tracker
python3 -m venv .venv && source .venv/bin/activate   # Python 3.10+
pip install -e ".[dev]"
python scripts/download_clips.py       # demo clips from Wikimedia Commons (~35 MB) into clips/

# the demo at the top: 4 drones, restricted zone, small-drone mode
python -m dronetrack run clips/dronetrack_magiclab24.webm --start 89 --end 107 \
    --imgsz 1280 --zones zones/magiclab.json --loiter 3
# -> runs/dronetrack_magiclab24/console.mp4, events.jsonl, tracks.csv, summary.json

python -m dronetrack run my_video.mp4 --device mps   # any video; mps = Apple GPU
python -m dronetrack bench                           # rebuild results/benchmark.md
python scripts/eval_real_clips.py                    # rebuild results/real_clips.md
python scripts/make_demo_gif.py                      # rebuild docs/*.gif
pytest                                               # 24 tests
```

Zones are polygons in 0-1 image coordinates, so the same file works at any resolution:

```json
{"zones": [
  {"name": "ZONE A", "level": "restricted", "polygon": [[0.46, 0.53], [0.72, 0.53], [0.72, 0.95], [0.46, 0.95]]}
]}
```

## Project layout

```
dronetrack/
  detector.py   YOLO wrapper (.pt, .onnx or Core ML)
  trackers.py   ByteTrack / BoT-SORT fed from any detections, configs in configs/
  analytics.py  speed, heading, zones, alerts (no model, fully unit-tested)
  hud.py        the console renderer
  pipeline.py   video in -> console video + logs out
  synth.py      synthetic videos with exact ground truth
  mot.py        IDF1, MOTA, ID switches
  bench.py      tracker benchmark + settings sweep
configs/        tracker settings (default and drone-tuned)
zones/          example zone files
assets/         drone sprites and background plates for the benchmark
results/        benchmark and real-clip results
```

## Credits

Video clips are from Wikimedia Commons under CC BY / CC BY-SA / public domain; full list in [CREDITS.md](CREDITS.md).
Detector trained on the [Seraphim drone detection dataset](https://huggingface.co/datasets/lgrzybowski/seraphim-drone-detection-dataset)
(CC BY 4.0). Tracking uses [Ultralytics](https://github.com/ultralytics/ultralytics)' ByteTrack and BoT-SORT
implementations, so this project is AGPL-3.0 like Ultralytics.
