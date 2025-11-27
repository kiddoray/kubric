# Copyright 2024 The Kubric Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import argparse
import os
import inspect
import pybullet as pb
import traceback

try:
  import trimesh  # fallback path
except Exception:
  trimesh = None


def compute_collision_mesh(
    source_path: str,
    target_path: str,
    stdout_path: str,
    resolution: int = 1_000_000,
    depth: int = 20,
    concavity: float = 0.001,
    planeDownsampling: int = 4,
    convexhullDownsampling: int = 4,
    alpha: float = 0.05,
    beta: float = 0.05,
    gamma: float = 0.0005,
    pca: int = 0,
    mode: int = 0,
    maxNumVerticesPerCH: int = 64,
    minVolumePerCH: float = 0.0001,
    convexhullApproximation: int = 1,
    oclAcceleration: int = 0,
    oclPlatformID: int = 0,
    oclDeviceID: int = 0,
):
  # Ensure target directory exists
  os.makedirs(os.path.dirname(target_path), exist_ok=True)
  # Explicitly disable OpenCL by default (more robust on headless boxes)
  # Some pybullet builds expose fewer VHACD kwargs. Filter by supported names.
  sig = None
  try:
    sig = inspect.signature(pb.vhacd)
  except Exception:
    pass

  kwargs = {
      "concavity": concavity,
      "alpha": alpha,
      "beta": beta,
      "gamma": gamma,
      "minVolumePerCH": minVolumePerCH,
      "resolution": resolution,
      "depth": depth,
      "planeDownsampling": planeDownsampling,
      "convexhullDownsampling": convexhullDownsampling,
      "pca": pca,
      "mode": mode,
      "maxNumVerticesPerCH": maxNumVerticesPerCH,
      "convexhullApproximation": convexhullApproximation,
      "oclAcceleration": oclAcceleration,
      "oclPlatformID": oclPlatformID,
      "oclDeviceID": oclDeviceID,
  }
  if sig is not None:
    allowed = set(sig.parameters.keys())
    # Remove the first three positional names if present (file paths)
    for k in list(kwargs.keys()):
      if k not in allowed:
        kwargs.pop(k, None)

  ok = False
  try:
    ok = pb.vhacd(source_path, target_path, stdout_path, **kwargs)
  except TypeError:
    # Last-resort fallback with only mandatory arguments
    ok = pb.vhacd(source_path, target_path, stdout_path)

  # If VHACD failed to produce the file, attempt a conservative fallback: convex hull
  if (not ok) or (not os.path.isfile(target_path)):
    if trimesh is not None:
      try:
        src = trimesh.load(source_path, process=False)
        if isinstance(src, trimesh.Scene):
          geoms = [g for g in src.geometry.values() if isinstance(g, trimesh.Trimesh)]
          if not geoms:
            return False
          mesh = trimesh.util.concatenate(geoms)
        else:
          mesh = src
        hull = mesh.convex_hull
        hull.export(target_path)
        return os.path.isfile(target_path)
      except Exception:
        traceback.print_exc()
        return False
    # No trimesh available for fallback
    return False

  return True


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('--source_path', type=str, required=True)
  parser.add_argument('--target_path', type=str, required=True)
  parser.add_argument('--stdout_path', type=str, required=True)
  # Optional VHACD tuning flags (defaults mirror our current choices)
  parser.add_argument('--resolution', type=int, default=1_000_000)
  parser.add_argument('--depth', type=int, default=20)
  parser.add_argument('--concavity', type=float, default=0.001)
  parser.add_argument('--planeDownsampling', type=int, default=4)
  parser.add_argument('--convexhullDownsampling', type=int, default=4)
  parser.add_argument('--alpha', type=float, default=0.05)
  parser.add_argument('--beta', type=float, default=0.05)
  parser.add_argument('--gamma', type=float, default=0.0005)
  parser.add_argument('--pca', type=int, default=0)
  parser.add_argument('--mode', type=int, default=0)
  parser.add_argument('--maxNumVerticesPerCH', type=int, default=64)
  parser.add_argument('--minVolumePerCH', type=float, default=0.0001)
  parser.add_argument('--convexhullApproximation', type=int, default=1)
  parser.add_argument('--oclAcceleration', type=int, default=0)
  parser.add_argument('--oclPlatformID', type=int, default=0)
  parser.add_argument('--oclDeviceID', type=int, default=0)
  args = parser.parse_args()
  ok = compute_collision_mesh(
      source_path=args.source_path,
      target_path=args.target_path,
      stdout_path=args.stdout_path,
      resolution=args.resolution,
      depth=args.depth,
      concavity=args.concavity,
      planeDownsampling=args.planeDownsampling,
      convexhullDownsampling=args.convexhullDownsampling,
      alpha=args.alpha,
      beta=args.beta,
      gamma=args.gamma,
      pca=args.pca,
      mode=args.mode,
      maxNumVerticesPerCH=args.maxNumVerticesPerCH,
      minVolumePerCH=args.minVolumePerCH,
      convexhullApproximation=args.convexhullApproximation,
      oclAcceleration=args.oclAcceleration,
      oclPlatformID=args.oclPlatformID,
      oclDeviceID=args.oclDeviceID,
  )
  if not ok:
    raise SystemExit(3)
