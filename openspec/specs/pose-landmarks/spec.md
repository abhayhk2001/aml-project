# pose-landmarks Specification

## Purpose
Produce per-frame 2D landmarks in pixel units, with explicit missing frames, from either the released REHAB26 arrays or local and public video, using one documented extraction configuration.

## Requirements

### Requirement: Landmark frame contract
Every pose source SHALL yield a float64 array of shape `(frames, 33, 4)` in MediaPipe joint order, with channels `x_px, y_px, z, visibility`. The image origin SHALL be at the upper left, and row `i` SHALL be decoded frame `i`. A frame without a detection SHALL be a `(33, 4)` row of NaN at its original index. z and visibility SHALL be left unscaled.

#### Scenario: Missing detection keeps index
- **WHEN** frame 10 of a stream has no detection
- **THEN** row 10 is all NaN and row 11 still holds frame 11

### Requirement: Released array adapter
The system SHALL load released `mediapipe/ex6/<video_id>_camN_2d.npy` members with pickling disabled. It SHALL require dtype float64, shape `(frames, 33, 4)` and finite values. It SHALL convert any all-zero `(33, 4)` row to NaN. It SHALL multiply x by the stream's measured frame width and y by its measured height. The release stores normalized coordinates, which contradicts its documentation, so the system SHALL reject a stream whose finite x/y values are not within a normalized range (about [-0.5, 1.5]). That check catches a future release that switches to pixels.

#### Scenario: Wrong dtype or shape
- **WHEN** a selected member is not float64 `(frames, 33, 4)`
- **THEN** the public feature run exits nonzero naming the member

#### Scenario: Zero rows become missing
- **WHEN** a released row is entirely zero
- **THEN** it is treated as a missing detection, not as landmarks at the origin

#### Scenario: Rescaling
- **WHEN** a landmark has normalized `(0.5, 0.25)` in a 1080×1920 stream
- **THEN** its pixel coordinates are `(540, 480)`

### Requirement: Video landmark extraction
Video extraction SHALL use MediaPipe 0.10.20 legacy Pose with `model_complexity=1`, `static_image_mode=False`, `smooth_landmarks=False` and `enable_segmentation=False`, and both confidence thresholds at 0.5. It SHALL restart the tracker per video, decode frames sequentially, convert BGR to RGB, and store `x*width, y*height, z, visibility`. It SHALL apply no smoothing after pose.

#### Scenario: Tracker restart
- **WHEN** two videos are extracted in one run
- **THEN** the second starts from a fresh tracker

### Requirement: Local video timing and orientation
Before annotation or extraction, the system SHALL check each local video with FFprobe for one video stream at constant 30 fps and upright orientation (no rotation metadata). A failing video SHALL be rejected with the documented FFmpeg normalization command (`-map 0:v:0 -vf fps=30 -c:v libx264 -pix_fmt yuv420p -an`) in the message. The FFmpeg/FFprobe version SHALL be recorded in QC.

#### Scenario: Variable frame rate
- **WHEN** a local video's frame timestamps are not constant 30 fps
- **THEN** the run exits nonzero naming the video and the normalization command

### Requirement: Public video timing for re-extraction
With `--pose-source reextract`, each selected public video SHALL be used at its native 30 fps without resampling or trimming. A stream with non-constant timing SHALL be marked unusable, with its rep keys retained as `source_unusable`.

#### Scenario: Unsafe public alignment
- **WHEN** a selected public video's timestamps are not constant 30 fps
- **THEN** every rep in that stream gets `feature_status=source_unusable` and the stream is listed in QC
