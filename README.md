# hand-portal

Reveal another background inside a shape formed by your hands.
MediaPipe tracks both hands, OpenCV builds a feathered mask, and the
area inside the shape shows a different scene. No green screen.
Thirteen hand gestures drive everything: frame, heart, and triangle
portals, a round portal that follows an OK sign, swipe and finger
count background control, border effects, particles, and ripple.

![Showcase screenshot](docs/screenshot.jpg)

Demo video: [demo/hand-portal-showcase-h264.mp4](demo/hand-portal-showcase-h264.mp4)
(28.4 seconds, H.264). It is a simulated demo, labelled on every
frame, because the build cloud has no webcam: simulated landmark
hands drive the exact production gesture classification, portal
state, and compositing code.

## Run it on your webcam

Windows PowerShell, one command:

```powershell
.\run.ps1
```

Linux or macOS:

```bash
./run.sh
```

First run creates a virtual environment, installs dependencies, and
downloads the MediaPipe hand landmarker model (about 7.5 MB) once.
Then hold both hands up, thumbs and index fingers framing a rectangle,
and the portal opens between your fingertips. The view starts clean,
just you, your hands, and the portal. Press G if you want the gesture
guide on screen, and G again to hide it.

## Gestures

Hold a sign for about a third of a second. Every gesture has hold-time
and cooldown, so one sign cannot fire twice, and a keyboard fallback.

| Gesture | How to make it | Effect | Key |
| --- | --- | --- | --- |
| Two-hand frame | Thumbs and index fingers frame a rectangle | Portal between fingertips | - |
| Hands apart / together | While framing, spread or close the hands | Portal zoom and glow follow | - |
| Swipe | Open hand sweeps left or right | Previous / next background | B / Space |
| Finger count 1-4 | Raise 1 to 4 fingers, thumb folded | Pick background 1 to 4 | 1-4 |
| Peace | Index and middle up, spread wide | Cycle border: glow, neon, lightning, fire, rainbow | E |
| OK sign | Thumb tip to index tip, three fingers up | Round portal follows the hand | C |
| Heart hands | Thumb tips and index tips touching, index curled | Heart portal | H |
| Triangle hands | Index tips touching at the top, thumbs below | Triangle portal | T |
| Open palm | One palm to the camera, held still | Portal fills the frame | F |
| Fist | Closed fist, held still | Portal closes | X |
| Thumbs up | Thumb up, fingers folded | Save a snapshot | S |
| Finger gun | Thumb and index out, other fingers folded | Particle burst at the fingertip | P |
| Wave | Open hand waves side to side | Ripple inside the portal | W |
| Pinch | Thumb tip to index tip, other fingers folded | Next background | Space |

Distinctness is designed in: peace spreads the fingers wide while
count 2 keeps them together, open palm sticks the thumb out while
count 4 folds it in, OK keeps three fingers up while pinch folds
them, and a moving open hand swipes instead of filling the frame.

Other keys: G guide, R record to `recordings/`, Q quit.

Process a video file instead of the webcam: `.\run.ps1 video.mp4`.

## What is inside

- `src/hand_portal/tracker.py`: MediaPipe HandLandmarker wrapper.
  Returns full 21-point landmarks for both hands in a stable
  left/right order.
- `src/hand_portal/gestures.py`: scale-invariant gesture
  classification from landmarks, pure NumPy so every sign is
  unit-tested with synthetic hands. Includes swipe and wave motion
  detectors and the hold-time plus cooldown gate.
- `src/hand_portal/synthetic.py`: synthetic landmark hands for tests
  and the labelled demo.
- `src/hand_portal/geometry.py`: monotone-chain convex hull, shoelace
  area, and velocity-aware exponential smoothing. Slow movement is
  stabilised hard, fast movement raises the smoothing factor so the
  portal does not trail behind your hands.
- `src/hand_portal/portal.py`: feathered masks for frame, circle,
  heart, triangle, and full-frame portals, five procedural border
  effects, ripple distortion, particle bursts, and fingertip trails.
  Border glow is blurred at half resolution, which measured much
  faster than a full-frame blur with the same look.
- `src/hand_portal/backgrounds.py`: four procedural scenes (sunset,
  starfield, ocean, neon grid) generated with NumPy and OpenCV, so the
  portal works offline with zero downloads. Drop images into
  `backgrounds/` and they join the rotation.
- `src/hand_portal/app.py`: live loop, gesture state machine,
  on-screen guide, FPS meter, recording, snapshots, and
  `config.toml` settings that need no code changes.

## Measured numbers

Measured on a small shared cloud CPU, 1280x720, compositing only
(camera capture and MediaPipe tracking not included). Reproduce with
`scripts/benchmark.py`.

- Frame portal compositing: 25.3 fps.
- Heart portal by border effect: glow 27.3 fps, neon 29.5 fps,
  lightning 30.7 fps, fire 28.4 fps, rainbow 27.1 fps.
- Smoothing cut fingertip jitter from 10.47 px to 4.54 px mean
  frame-to-frame movement in the benchmark.
- 60 unit tests cover hull geometry, masks, compositing, every
  gesture pose mirrored and at three scales, distinctness pairs,
  swipe and wave detectors, border effects, particles, and the
  gesture state machine.

## Troubleshooting

Tangan tidak terdeteksi (hands 0)? Coba ini dulu:

- Jarak tangan ke kamera sekitar setengah meter, jangan terlalu dekat.
- Cahaya terang dari depan, jangan membelakangi jendela atau lampu.
- Pastikan kedua tangan masuk frame sepenuhnya, tidak terpotong tepi.
- Gerakkan tangan pelan-pelan, gerakan cepat bikin blur dan susah dibaca.

In short: hands about half a meter from the camera, bright light in
front of them, fully inside the frame, moving slowly. The detector
already brightens dark frames and uses a loose confidence threshold
(`min_confidence` in `config.toml`), but light and distance still
matter most.

## Honest limitations

- Frame, heart, and triangle portals need both hands visible.
  One-hand gestures work with a single hand; crossed hands or fingers
  pointing at the camera can collapse a shape and close the portal.
- Gesture thresholds are proven on synthetic landmarks, not yet on a
  real webcam. Heart versus triangle and peace versus count 2 are
  the pairs most likely to need calibration after a live try.
- MediaPipe confidence drops in dark rooms and with motion blur.
  Good light in front of the hands matters more than camera quality.
- The simulated demo proves classification, state, and compositing,
  not tracking quality on real hands. That proof comes from the first
  run on a real webcam.

## Credits

- Hand tracking: MediaPipe HandLandmarker by Google.
- Inspired by a LinkedIn experiment by Safvan Sidheeq using MediaPipe,
  OpenCV, convex hull polygons, and binary masks.

Python, MediaPipe, OpenCV, NumPy. MIT license.
