# hand-portal

Reveal another background inside a polygon formed by your fingertips.
MediaPipe tracks the thumb and index fingertips of both hands, OpenCV
builds a feathered mask from their convex hull, and the area inside the
frame shows a different scene. No green screen.

![Showcase screenshot](docs/screenshot.jpg)

Demo video: [demo/hand-portal-showcase.mp4](demo/hand-portal-showcase.mp4)
(18.6 seconds). The first segment is a real stock clip with real
MediaPipe tracking. The second segment is synthetic and labelled as
such, because the build cloud has no webcam and stock footage rarely
frames a wide portal. Both segments run the same compositing code.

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
and the portal opens between your fingertips.

Controls:

- Pinch thumb to index on either hand, hold briefly: next background
- Space: next background
- R: start or stop recording to `recordings/`
- S: save a snapshot PNG
- Q: quit

Process a video file instead of the webcam: `.\run.ps1 video.mp4`.

## What is inside

- `src/hand_portal/tracker.py`: MediaPipe HandLandmarker wrapper.
  Returns the four portal corners in a stable left/right order, plus a
  pinch gesture detector with hold time and cooldown so one pinch
  cannot fire twice.
- `src/hand_portal/geometry.py`: monotone-chain convex hull, shoelace
  area, and velocity-aware exponential smoothing. Slow movement is
  stabilised hard, fast movement raises the smoothing factor so the
  portal does not trail behind your hands.
- `src/hand_portal/portal.py`: feathered alpha mask and glowing edge.
  The glow is blurred at half resolution, which measured much faster
  than a full-frame blur with the same look.
- `src/hand_portal/backgrounds.py`: four procedural scenes (sunset,
  starfield, ocean, neon grid) generated with NumPy and OpenCV, so the
  portal works offline with zero downloads. Drop images into
  `backgrounds/` and they join the rotation.
- `src/hand_portal/app.py`: live loop with FPS meter, recording,
  snapshots, and `config.toml` settings (smoothing, feather, glow,
  confidence, pinch threshold) that need no code changes.

## Measured numbers

Measured on a small shared cloud CPU, 1280x720:

- Compositing throughput: 20.3 fps, up from 11.9 fps before caching
  procedural backgrounds between refreshes and blurring the glow at
  half resolution. Reproduce with `scripts/benchmark.py`.
- Full pipeline on the real stock clip (MediaPipe tracking plus
  compositing): 12.0 fps processing. A normal laptop CPU should do
  better; the cloud CPU here is shared and slow.
- Portal visible in 102 of 198 frames (51.5 percent) of the stock
  clip, because the person only raises both hands for part of it.
  When fewer than two hands are visible, the portal closes instead of
  guessing.
- Smoothing cut fingertip jitter from 9.21 px to 4.32 px mean
  frame-to-frame movement on the synthetic segment, and from 10.47 px
  to 4.54 px in the benchmark. On the real clip jitter only fell from
  7.45 px to 6.87 px, because there the hands genuinely move and
  smoothing correctly follows them.
- 11 unit tests cover hull geometry, mask inside/outside behaviour,
  compositing, background cycling, and the pinch gesture.

## Honest limitations

- The portal needs both hands visible with thumbs and index fingers
  reasonably spread. One hand, crossed hands, or fingers pointing at
  the camera collapse the polygon and the portal closes.
- The mask is a convex hull, so the portal is always a convex shape.
  It cannot follow a concave finger frame exactly.
- Backgrounds are flat scenes mapped to the full frame, not a 3D
  window with parallax. Moving your head does not change the view
  inside the portal.
- MediaPipe confidence drops in dark rooms and with motion blur.
  Good light in front of the hands matters more than camera quality.
- The synthetic demo segment proves the compositing and framing, not
  tracking quality. Tracking is proven on the stock segment and will
  be proven properly the first time it runs on a real webcam.

## Credits

- Hand tracking: MediaPipe HandLandmarker by Google.
- Stock clip in the demo: "Man in Black Suit Making Gesture with Both
  Hands" by whiterecord on Pexels, free license,
  https://www.pexels.com/video/man-in-black-suit-making-gesture-with-both-hands-9862195/
- Inspired by a LinkedIn experiment by Safvan Sidheeq using MediaPipe,
  OpenCV, convex hull polygons, and binary masks.

Python, MediaPipe, OpenCV, NumPy. MIT license.
