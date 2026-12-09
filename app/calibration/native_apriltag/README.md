# Exact-coordinate AprilTag candidate accelerator

Derived from OpenCV 4.11.0 modules/objdetect/src/aruco/apriltag (Apache-2.0; original copyright notices retained).
Changes: scan non-overlapping current-frame candidate windows, translate fixed-point edge samples back to original image coordinates **before** the unchanged quad line fitting, read full-frame image for fitting, expose a C ABI. No downsampling, corner-method replacement, previous-frame coordinates, or fast-math.

Independent windows run in parallel with thread-local edge/fitting state. Results are gathered in the original window order before global candidate ordering and decoding; no shared fitting coordinates or previous-frame state.

Python decoding uses the original dictionary and detector thresholds. Overlapping windows are merged. Original full-frame hash buckets preserve candidate order when perimeters tie. Unsupported settings, ambiguous IDs, hash collisions, or uncertain candidate grouping fall back to the standard full-frame OpenCV detector on the same frame.

Build on RK3588/Debian (requires existing libopencv-dev): `sh build.sh`.

Optional: enable with GEARVISION_NATIVE_APRILTAG=1 after regression verification. The Python OpenCV version is pinned to 4.11.0; absent libraries or unsupported platforms keep the reference path. Native bridge uses Debian OpenCV 4.6 core types; paired output equality is verified on the target board.

`libexact_remap.so` is an additional optional bridge enabled with `GEARVISION_NATIVE_REMAP=1`. It uses the original CV_16SC2/CV_16UC1 undistortion maps, BGR uint8 input, INTER_LINEAR interpolation and zero constant borders. It runs the system OpenCV remap with an independent eight-thread pool, leaving the Python wheel's four-thread pool unchanged. It does not combine undistortion with perspective resampling. Non-contiguous/unsupported inputs, missing libraries or native errors use the Python OpenCV reference. Output equality is checked on captured frames, all 1024 fractional interpolation indices, borders and multiple image sizes before deployment.
