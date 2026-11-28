from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

cv2.setNumThreads(1)
data = Path("../data")
poses = pd.read_csv(data / "raw/sealoc/meta/camera_poses.csv").set_index("camera_label")
path = data / "cache/depth/r23685bc_20140616_225022_s336"
frames = pd.read_csv(path / "frames.csv").sort_values("timestamp")
K = pd.read_json(path / "intrinsics.json", typ="series")
calib = np.array([[K.fx,0,K.cx],[0,K.fy,K.cy],[0,0,1]])
dist = np.array(K.dist)
images = np.load(path / "images.npy", mmap_mode="r")
depths = np.load(path / "stereo.npy", mmap_mode="r")
S = np.array([[0,1,0],[1,0,0],[0,0,-1.]])
factor = 6_371_000 * np.pi / 180
sift = cv2.SIFT_create()
matcher = cv2.BFMatcher(cv2.NORM_L2)
candidates = {}

def observed(i,j):
    keypoints = []
    for k in (i,j):
        gray = cv2.cvtColor(images[k].transpose(1,2,0).copy(),cv2.COLOR_RGB2GRAY)
        keypoints.append(sift.detectAndCompute(gray,None))
    (u,a),(v,b) = keypoints
    if a is None or b is None or len(a) < 8 or len(b) < 8:
        return None
    m = [m for m,n in matcher.knnMatch(a,b,k=2) if m.distance < .72*n.distance]
    if len(m) < 8:
        return None
    x,y = map(np.asarray, zip(*[(u[k.queryIdx].pt,v[k.trainIdx].pt) for k in m]))
    H, valid = cv2.findHomography(x, y, cv2.RANSAC, 2.)
    if H is None:
        return None
    measured = depths[i][np.rint(x[:,1]).astype(int), np.rint(x[:,0]).astype(int)].astype(np.float32)
    good = (measured > 0) & valid.ravel().astype(bool)
    if good.sum() < 8:
        return None
    x,y,z = x[good],y[good],measured[good]
    rays = cv2.undistortPoints(x[:,None,:],calib,dist)[:,0]
    return np.column_stack([rays, np.ones(len(z))])*z[:,None],y

for p in np.linspace(30, len(frames)-30, 24, dtype=int):
    first,second = frames.iloc[p:p+2].itertuples()
    points = observed(first.index,second.index)
    if points is None:
        continue
    q, y = points
    u,v = [poses.loc[f.image_label] for f in (first,second)]
    coords = ["longitude","latitude","height"]
    delta = u[coords].to_numpy(dtype=float) - v[coords].to_numpy(dtype=float)
    delta[:2] *= np.array([np.cos(np.deg2rad(v.latitude)),1.]) * factor
    R1,R2 = Rotation.from_euler("ZYX", [[u.yaw,u.pitch,u.roll],[v.yaw,v.pitch,v.roll]], degrees=True).as_matrix()
    for use_ned in (False,True):
        basis_out = S if use_ned else np.eye(3)
        for transpose in (False,True):
            for angle in (0,90,180,270):
                A = Rotation.from_euler("Z", angle, degrees=True).as_matrix()
                U,V = [basis_out @ (R.T if transpose else R) @ A for R in (R1,R2)]
                p2 = (q @ U.T + delta) @ V
                xy, _ = cv2.projectPoints(p2,np.zeros(3),np.zeros(3),calib,dist)
                errors = np.linalg.norm(xy[:,0]-y,axis=1)
                candidates.setdefault((use_ned,transpose,angle), []).append(errors)
for key, row in sorted(candidates.items(), key=lambda item: np.median(np.concatenate(item[1]))):
    values = np.concatenate(row)
    print(key, len(row),len(values),np.quantile(values,[.5,.9]))
