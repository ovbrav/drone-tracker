# Credits

All video comes from Wikimedia Commons under free licenses. Clips are not stored in this repo;
`python scripts/download_clips.py` fetches the 480p versions into `clips/`.

| Clip | Author | License | Used for |
|---|---|---|---|
| [MagicLab - 24 Drone Flight.webm](https://commons.wikimedia.org/wiki/File:MagicLab_-_24_Drone_Flight.webm) | Marco Tempest | CC BY 3.0 | demo.gif, real-clip eval, sprites |
| [RC Drone bot at Mini Maker Faire in Tyler.oggtheora.ogv](https://commons.wikimedia.org/wiki/File:RC_Drone_bot_at_Mini_Maker_Faire_in_Tyler.oggtheora.ogv) | Paul M. Budd | CC BY-SA 3.0 | demo-sky.gif, real-clip eval, sprites, cloudy plate |
| [Hawk attacks drone.webm](https://commons.wikimedia.org/wiki/File:Hawk_attacks_drone.webm) | Michael deAgonia | CC BY 3.0 | no-drone false-alarm check, terrain plate |
| [BLM drone training (34216006294).webm](https://commons.wikimedia.org/wiki/File:BLM_drone_training_(34216006294).webm) | BLM Oregon & Washington | Public domain | sprites |
| [Video of Takeoff (7007215049).webm](https://commons.wikimedia.org/wiki/File:Video_of_Takeoff_(7007215049).webm) | USFWS Mountain Prairie | Public domain | sprites |
| [UAS Aerial Targets at Grafenwoehr Training Area (1024962).webm](https://commons.wikimedia.org/wiki/File:UAS_Aerial_Targets_at_Grafenwoehr_Training_Area_(1024962).webm) | U.S. Army TSAE by Pfc. Qu Ron Elliott-Nguyen | Public domain | blue-sky plate |

Derived files in this repo:

- `assets/sprites/`: drones cut out of the MagicLab (CC BY 3.0), Maker Faire (CC BY-SA 3.0), BLM and USGS (public domain) clips.
  Sprites from the Maker Faire clip are shared under CC BY-SA 3.0.
- `assets/plates/`: `cloudy.jpg` from the Maker Faire clip (CC BY-SA 3.0, drone painted out), `blue.jpg` from the Grafenwoehr clip
  (public domain), `terrain.jpg` from "Hawk attacks drone" (CC BY 3.0).
- `docs/demo.gif` is made from the MagicLab clip (CC BY 3.0, Marco Tempest). `docs/demo-sky.gif` is made from the Maker Faire clip
  (CC BY-SA 3.0, Paul M. Budd) and is shared under CC BY-SA 3.0.
- The detector `models/drone-yolo26n-v2.pt` comes from [drone-detector](https://github.com/ovbrav/drone-detector), trained on the
  Seraphim drone dataset (CC BY 4.0).
