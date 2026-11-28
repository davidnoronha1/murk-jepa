# Measured gate and flare ranges in a real pool

Use the intended front camera inside its housing. Fix focus, recording resolution and crop, then calibrate in the pool with an underwater checkerboard or known-size board. Save intrinsics and the underwater rectification map. Preserve the raw video and its timestamps.

1. Record the gate and each flare at approximate distances of 0.5, 1, 2, 3, 5 and 8 m. Put the camera on a marked rail or at surveyed static stations. Measure the camera and target positions independently with a tape or surveyed fixture. Record the camera optical center, heading and target reference point so both axial depth and slant range can be calculated. A pressure reading gives camera submergence.
2. Record repeated approaches at head-on and oblique angles, with poses near and far and with the whole gate or one post visible. Save a clear static segment at every measured station. If scoring a moving approach, record synchronized external position and heading for the camera and survey the fixed target pose. Otherwise score only the static stations.
3. Repeat under the available lighting and visibility conditions. Keep entire runs together when choosing calibration and test sets. Reserve at least one full approach for each key condition and point the camera at some scenes with no target to measure false detections.
4. For an object-level test, label the visible gate posts or flare tip in the image. A surveyed point should be compared with depth at its labeled image location. For whole-mask scores, capture calibrated stereo or an independent dense depth reference in that same view. Fix the reference definition before comparing the learned model, known-size geometry, and the fixed-range baseline.

Recommended manifest columns

```csv
run_id,split,timestamp_ns,image,target_type,target_id,reference_point,reference_axial_m,reference_slant_m,measurement_method,reference_uncertainty_m,calibration_id,view_angle_deg,visibility_note
```

Report coverage, false detections, median and mean error in metres, and fraction of misses of at least 0.5 m by target and distance. For a full pose check, include the independently measured gate orientation and labeled 2D corners. The public Narwhal recording supports a visual test while independent ranges are unavailable.
