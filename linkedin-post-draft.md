# LinkedIn post draft (do not post without Rangga reviewing the demo first)

I built a small hand portal this week: hold both hands up, frame a
rectangle with your thumbs and index fingers, and the area inside your
fingertips shows a different scene. No green screen.

It started with one gesture and now has thirteen. Heart hands open a
heart portal, triangle hands a triangle, an OK sign carries a round
portal around the screen, peace cycles the border effect, finger
count picks the background, swipe and wave control the scene, a
finger gun fires particles, and a fist closes it all. MediaPipe
tracks both hands, OpenCV composites a procedural background inside a
feathered mask, and the whole effect is controlled by hand.

A few things I measured while building it:

- Raw fingertip tracking jitters, and a jittery portal looks broken.
  Velocity-aware smoothing cut mean frame-to-frame movement from
  10.47 px to 4.54 px in the benchmark, while still following fast
  hand movement without trailing behind.
- Gesture distinctness was the hard part: peace versus two fingers,
  open palm versus four fingers, OK versus pinch, heart versus
  triangle. Each pair splits on one deliberate geometric difference,
  and all of them are unit-tested on synthetic landmarks, mirrored
  and at three scales.
- Compositing at 720p runs at 25 to 31 fps on a small shared CPU
  depending on the border effect, measured with a benchmark script
  in the repo.
- The demo video is simulated and labelled on every frame, because
  my build cloud has no webcam. It drives the real classification and
  compositing code; the real-hands proof comes from my own webcam.

60 unit tests cover the geometry, masks, compositing, every gesture,
and the state machine. Next step is running it on my own webcam and
filming the real gestures.

Code: https://github.com/rangga-jakti/hand-portal
Python, MediaPipe, OpenCV, NumPy.

#Python #ComputerVision #OpenCV #MediaPipe #BackendDevelopment
