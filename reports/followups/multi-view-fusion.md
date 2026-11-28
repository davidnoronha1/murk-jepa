# Multi-view Murk-Depth fusion

The existing SEALOC cache contains enough geometry to build a small seabed fusion pilot without new downloads. A read-only reprojection check matched 1,379 stereo-supported points across 22 adjacent validation frame pairs at 336 × 448. Reprojection error was 0.53 px median and 1.34 px at the 90th percentile with the camera-to-world transform below.

## Geometry to use

- Join each cache row in `frames.csv` to the registered pose row through `image_label = camera_label`. Cross-check visit and a unique match. Sort the selected rows by `timestamp` for temporal windows, while retaining their original memmap indices. The stored cache rows are shuffled relative to capture time.
- Read intrinsics from each visit's `intrinsics.json`. `DepthFrames.intrinsics` exposes the first visit's calibration, so instances used for geometric processing should stay visit-specific or read each visit's calibration explicitly.
- `backproject` in `src/murkjepa/depth/pointcloud.py` produces optical coordinates with x image-right, y image-down and z forward. The stereo cache and Murk-Depth predictions use optical-axis Z in the original distorted left image, so use the backprojector's default undistortion and scaled intrinsics. Use `cv2.projectPoints` with visit distortion when reprojecting into an original image.
- Use the site-local ENU position from `SealocDataset.pose(i)[:3, 3]`. The rotation currently returned by that loader is just the ZYX attitude matrix. Complete the camera-to-ENU rotation explicitly.

```python
ned_to_enu = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
optical_to_vehicle = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
optical_to_enu = ned_to_enu @ pose[:3, :3] @ optical_to_vehicle
xyz_enu = xyz_optical @ optical_to_enu.T + pose[:3, 3]
```

SEALOC defines the NED world axes and the vehicle frame at the left optical center. The optical-to-vehicle quarter turn above was selected by reprojecting matched image features using cached stereo depths. The next candidate among the tested sign, axis and quarter-turn alternatives had 70.6 px median error. The inexpensive check can be repeated with `.venv/bin/python reports/followups/check-fusion-reprojection.py` from the repository root. [SEALOC methods, section 2.5](https://pmc.ncbi.nlm.nih.gov/articles/PMC13284073/#SEC2.5)

## Validation pilot

1. Use the same 336 × 448 inference path as `scripts/depth_demo.py`, with `runs/depth/train_base/best.pt` for severities 0 and 8. Preserve raw metric predictions. Select 20 consecutive frames from the 2014 validation visit `r23685bc_20140616_225022_s336`, timestamp-sorted positions 790–809. Median adjacent footprint IoU is 0.678, using footprint convex hulls as a window-selection heuristic, and median stereo-valid fraction is 0.709. The original cache indices are `1422, 1019, 1140, 1467, 2003, 97, 203, 2053, 2175, 1769, 1016, 1138, 724, 837, 435, 559, 896, 1433, 1767, 1888`.
2. Backproject clean stereo first and write a single ENU point cloud with the camera centers. Backproject each model prediction separately using the input frame's geometry and clean RGB for display. For the geometric comparison, apply the stereo-valid mask symmetrically. Show the model's full predicted coverage as a separate rendering with no stereo-based exclusion. The demo already provides PLY writing and HTML rendering.
3. Fuse points with per-cell robust height aggregation on a 5 cm ENU grid. Estimate a per-frame cell height first, then take the median across contributing frames so one close view cannot dominate. Preserve observation counts and show cells supported by at least two frames. Export a PLY cloud and a height raster for stereo and each student condition. Evaluate the height maps before triangulating connected cells into a mesh. For general vertical geometry a height raster cannot represent multiple surfaces at the same EN location.
4. Hold out every fourth frame from fusion, reproject each fused result into its cameras with a nearest-depth buffer, and compare against its valid stereo. Report overlap coverage, per-frame AbsRel, median signed depth error and RMSE. For non-overlapping frames report missing coverage. Include stereo fusion as the upper reference, a nearest-available single observation, and the single-frame raw student as baselines. Compare paired errors on a common mask and report each method's own coverage. Report inter-view disagreement from overlapping support separately so smoothing cannot hide seams. Do not use a stereo fit on each student frame for raw results.
5. After validation, freeze reconstruction thresholds and repeat within one held-out `qdch0ftq` visit. Do not merge cross-year visits at first. Pose misregistration and landscape changes can otherwise distort geometry comparisons.

The first implementation can be a `scripts/depth_fuse.py` entry point, reusing the registered pose/image loader, depth-cache reader, depth-demo inference and existing point cloud helpers. A unit regression should check downward projection and a known two-camera transform, while the reported stereo reprojection test checks the real metadata conventions.
