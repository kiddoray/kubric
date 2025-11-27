#!/usr/bin/env python3
"""
Generic OBJ → Kubric asset converter.

This script generalizes shapenet2kubric/convert.py to work on arbitrary OBJ files
or folders of OBJs. It performs the following stages per asset (configurable):

  0) obj2gltf:            source.obj → visual_geometry_pre.glb
  1) manifold:            source.obj → model_watertight.obj (watertight mesh)
  2) VHACD (PyBullet):    model_watertight.obj → collision_geometry.obj
  3) Blender clean mesh:  visual_geometry_pre.glb → visual_geometry.glb
  4) URDF + data.json:    compute properties, write object.urdf & data.json
  5) Pack tarball:        kubric.tar.gz (visual_geometry.glb, collision_geometry.obj,
                         model_watertight.obj, object.urdf, data.json)
  6) Move/Rename:         Move kubric.tar.gz to output_dir/<asset_id>.tar.gz

Requirements:
  - External tools: obj2gltf, manifold
  - Python deps: trimesh, pybullet, kubric.safeimport.bpy (for stage 3 via Blender)
  - Sibling scripts: bpy_clean_mesh.py, pybullet_vhacd.py, urdf_template.py, trimesh_utils.py

Usage examples:
  python generic_convert.py --inputs /path/to/A.obj /path/to/B.obj --out /tmp/kubric_out --stages 0 1 2 3 4 5 6
  python generic_convert.py --inputs /path/to/folder --glob "**/*.obj" --out /tmp/kubric_out --stages 1 2 4 5 6
"""

import argparse
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from typing import List, Tuple

# Local helpers from the ShapeNet pipeline
SCRIPT_DIR = Path(__file__).resolve().parent
PY_VHACD = SCRIPT_DIR / 'pybullet_vhacd.py'
BPY_CLEAN = SCRIPT_DIR / 'bpy_clean_mesh.py'

sys.path.insert(0, str(SCRIPT_DIR))
from urdf_template import URDF_TEMPLATE  # noqa: E402
import trimesh_utils  # noqa: E402


logger = logging.getLogger("generic_convert")


def run(cmd: str, check: bool = True) -> int:
  ret = subprocess.run(cmd, shell=True)
  if check and ret.returncode != 0:
    logger.error(f"Command failed ({ret.returncode}): {cmd}")
  return ret.returncode


def stage0_obj2gltf(source_obj: Path, vis_pre_glb: Path) -> None:
  if vis_pre_glb.is_file():
    logger.debug(f"[stage0] skip (exists): {vis_pre_glb}")
    return
  vis_pre_glb.parent.mkdir(parents=True, exist_ok=True)
  cmd = f'obj2gltf -i "{source_obj}" -o "{vis_pre_glb}"'
  logger.debug(f"[stage0] {cmd}")
  run(cmd)
  if not vis_pre_glb.is_file():
    logger.error(f"[stage0] failed to create {vis_pre_glb}")


def stage1_manifold(source_obj: Path, watertight_obj: Path) -> None:
  if watertight_obj.is_file():
    logger.debug(f"[stage1] skip (exists): {watertight_obj}")
    return
  watertight_obj.parent.mkdir(parents=True, exist_ok=True)

  cmd = f'/home/kiddoray/ManifoldPlus/build/manifold --input "{source_obj}" --output "{watertight_obj}"'
  logger.debug(f"[stage1] {cmd}")
  run(cmd)
  
  # # Prefer Python API if manifold3d is available; otherwise use CLI
  # try:
  #   import importlib
  #   import numpy as np  # noqa: F401
  #   import trimesh  # noqa: F401
  #   _ = importlib.import_module('manifold3d')  # ensure importable

  #   logger.debug("[stage1] Using Python manifold3d to create watertight mesh")

  #   # Load source OBJ (merge to single Trimesh if it's a scene)
  #   src = trimesh.load(str(source_obj), process=False)
  #   if isinstance(src, trimesh.Scene):
  #     geoms = [g for g in src.geometry.values() if isinstance(g, trimesh.Trimesh)]
  #     if not geoms:
  #       logger.error(f"[stage1] No mesh geometry found in scene: {source_obj}")
  #       return
  #     mesh = trimesh.util.concatenate(geoms)
  #   else:
  #     mesh = src

  #   # Ensure triangulated faces (best-effort). Some trimesh versions modify in-place.
  #   try:
  #     mesh = mesh.copy()
  #     try:
  #       mesh.triangulate()
  #     except TypeError:
  #       tri = mesh.triangulate()
  #       if tri is not None:
  #         mesh = tri
  #   except Exception:
  #     pass

  #   verts = np.asarray(mesh.vertices, dtype=np.float32)
  #   faces = np.asarray(mesh.faces, dtype=np.int32)

  #   # Build manifold and extract watertight mesh
  #   M = importlib.import_module('manifold3d')
  #   mf_mesh = M.Mesh(verts, faces)
  #   mani = M.Manifold(mf_mesh)
  #   res = mani.to_mesh()

  #   # Support both legacy (tuple) and newer (Mesh object) returns
  #   out_verts = out_tris = None
  #   try:
  #     out_verts, out_tris = res  # tuple path
  #   except Exception:
  #     mesh_obj = res
  #     # 1) Known attribute pairs across versions
  #     for v_attr, f_attr in [("verts", "tri_verts"), ("vertPos", "triVerts"), ("vertices", "triangles"), ("vertices", "faces")]:
  #       if hasattr(mesh_obj, v_attr) and hasattr(mesh_obj, f_attr):
  #         out_verts = getattr(mesh_obj, v_attr)
  #         out_tris = getattr(mesh_obj, f_attr)
  #         break
  #     # 2) Heuristic: probe numpy arrays on the object for (N,3) float vs int
  #     if out_verts is None or out_tris is None:
  #       v_cands = []
  #       f_cands = []
  #       for name in dir(mesh_obj):
  #         if name.startswith("_"):
  #           continue
  #         try:
  #           val = getattr(mesh_obj, name)
  #         except Exception:
  #           continue
  #         try:
  #           import numpy as _np
  #           if isinstance(val, _np.ndarray) and val.ndim == 2 and val.shape[1] == 3:
  #             if val.dtype.kind in ("f", "d"):
  #               v_cands.append((name, val))
  #             elif val.dtype.kind in ("i", "u"):
  #               f_cands.append((name, val))
  #         except Exception:
  #           continue
  #       # Prefer candidates with helpful names
  #       def _score(name: str, kind: str) -> int:
  #         n = name.lower()
  #         if kind == "v":
  #           return ("vert" in n) * 3 + ("pos" in n) * 2 + ("v" == n) * 1
  #         else:
  #           return ("tri" in n) * 3 + ("face" in n) * 2 + ("idx" in n or "index" in n) * 1
  #       if v_cands:
  #         v_cands.sort(key=lambda x: _score(x[0], "v"), reverse=True)
  #         out_verts = v_cands[0][1]
  #       if f_cands:
  #         f_cands.sort(key=lambda x: _score(x[0], "f"), reverse=True)
  #         out_tris = f_cands[0][1]
  #   if out_verts is None or out_tris is None:
  #     raise TypeError("Unsupported manifold3d Mesh return type; missing expected attributes")

  #   out = trimesh.Trimesh(vertices=np.asarray(out_verts), faces=np.asarray(out_tris), process=False)
  #   out.export(str(watertight_obj))
  # except Exception as py_e:
  #   logger.warning(f"[stage1] Python manifold3d path failed ({py_e}); trying CLI...")
  #   cmd = f'manifold --input "{source_obj}" --output "{watertight_obj}"'
  #   logger.debug(f"[stage1] {cmd}")
  #   run(cmd)

  if not watertight_obj.is_file():
    logger.error(f"[stage1] failed to create {watertight_obj}")


def stage2_vhacd(source_obj: Path, collision_obj: Path, stdout_path: Path) -> None:
  if collision_obj.is_file():
    logger.debug(f"[stage2] skip (exists): {collision_obj}")
    return
  collision_obj.parent.mkdir(parents=True, exist_ok=True)
  cmd = (
      f'python "{PYV_HACD}" '
      f'--source_path="{source_obj}" --target_path="{collision_obj}" '
      f'--stdout_path="{stdout_path}"'
  )
  logger.debug(f"[stage2] {cmd}")
  run(cmd)
  if not collision_obj.is_file():
    logger.error(f"[stage2] failed to create {collision_obj}")


def stage3_clean_visual(asset_id: str, vis_pre_glb: Path, vis_glb: Path) -> None:
  if vis_glb.is_file():
    logger.debug(f"[stage3] skip (exists): {vis_glb}")
    return
  vis_glb.parent.mkdir(parents=True, exist_ok=True)
  cmd = (
      f'python "{BPY_CLEAN}" '
      f'--source_path="{vis_pre_glb}" --target_path="{vis_glb}" '
      f'--asset_id="{asset_id}"'
  )
  logger.debug(f"[stage3] {cmd}")
  run(cmd)
  if not vis_glb.is_file():
    logger.error(f"[stage3] failed to create {vis_glb}")


def _get_object_volume(obj_path: Path, density: float = 1.0) -> dict:
  tmesh = trimesh_utils.get_tmesh(str(obj_path))
  return {"volume": tmesh.volume, "surface_area": tmesh.area, "mass": tmesh.volume * density}


def _get_visual_counts(mesh_path: Path) -> dict:
  tmesh = trimesh_utils.get_tmesh(str(mesh_path))
  return {"nr_vertices": len(tmesh.vertices), "nr_faces": len(tmesh.faces)}


def stage4_urdf_and_json(asset_id: str, work_kubric: Path) -> dict:
  coll = work_kubric / 'collision_geometry.obj'
  watertight = work_kubric / 'model_watertight.obj'
  vis = work_kubric / 'visual_geometry.glb'
  urdf_out = work_kubric / 'object.urdf'
  json_out = work_kubric / 'data.json'

  properties = trimesh_utils.get_object_properties(coll)
  properties.update(_get_object_volume(watertight))
  properties.update(_get_visual_counts(vis))
  properties["id"] = asset_id

  # Write URDF
  urdf_str = URDF_TEMPLATE.format(**properties)
  urdf_out.write_text(urdf_str)

  # Write data.json in a generic FileBasedObject format
  asset_entry = {
      "id": asset_id,
      "asset_type": "FileBasedObject",
      "kwargs": {
          "bounds": properties["bounds"],
          "mass": properties["mass"],
          "render_filename": "visual_geometry.glb",
          "simulation_filename": "object.urdf",
      },
      "metadata": {
          "watertight_mesh_filename": "model_watertight.obj",
          "nr_faces": properties["nr_faces"],
          "nr_vertices": properties["nr_vertices"],
          "surface_area": properties["surface_area"],
          "volume": properties["volume"],
      }
  }
  import json
  json_out.write_text(json.dumps(asset_entry, indent=4, sort_keys=True))
  return properties


def stage5_pack_tar(work_kubric: Path, target_tar: Path) -> None:
  if target_tar.is_file():
    logger.debug(f"[stage5] skip (exists): {target_tar}")
    return
  with tarfile.open(target_tar, 'w:gz') as tar:
    for name in [
        'visual_geometry.glb',
        'collision_geometry.obj',
        'model_watertight.obj',
        'object.urdf',
        'data.json']:
      tar.add(work_kubric / name, arcname=name)


def stage6_move(source_tar: Path, final_tar: Path) -> None:
  final_tar.parent.mkdir(parents=True, exist_ok=True)
  shutil.move(str(source_tar), str(final_tar))


def convert_one(source_obj: Path, out_dir: Path, stages: List[int]) -> Tuple[str, Path]:
  
  # for omniobject3d, asset_id is the folder/Scan name
  asset_id = source_obj.parent.parent.name
  # asset_id = source_obj.stem
  work_root = out_dir / asset_id
  work_kubric = work_root / 'kubric'
  work_kubric.mkdir(parents=True, exist_ok=True)

  vis_pre_glb = work_kubric / 'visual_geometry_pre.glb'
  watertight_obj = work_kubric / 'model_watertight.obj'
  collision_obj = work_kubric / 'collision_geometry.obj'
  vhacd_stdout = work_kubric / 'stage2_stdout.txt'
  vis_glb = work_kubric / 'visual_geometry.glb'
  tmp_tar = work_root / 'kubric.tar.gz'
  final_tar = out_dir / f'{asset_id}.tar.gz'

  if 0 in stages:
    stage0_obj2gltf(source_obj, vis_pre_glb)
  if 1 in stages:
    stage1_manifold(source_obj, watertight_obj)
  if 2 in stages:
    stage2_vhacd(watertight_obj if watertight_obj.exists() else source_obj, collision_obj, vhacd_stdout)
  if 3 in stages:
    stage3_clean_visual(asset_id, vis_pre_glb, vis_glb)
  if 4 in stages:
    stage4_urdf_and_json(asset_id, work_kubric)
  if 5 in stages:
    stage5_pack_tar(work_kubric, tmp_tar)
  if 6 in stages:
    stage6_move(tmp_tar, final_tar)

  return asset_id, final_tar if final_tar.exists() else tmp_tar


def gather_inputs(inputs: List[str], glob_pat: str) -> List[Path]:
  result: List[Path] = []
  for raw in inputs:
    p = Path(raw)
    if p.is_file() and p.suffix.lower() == '.obj':
      result.append(p)
    elif p.is_dir():
      result.extend(sorted(p.glob(glob_pat)))
    else:
      logger.warning(f"Skipping unsupported input: {p}")
  # unique
  uniq = []
  seen = set()
  for x in result:
    if x not in seen:
      seen.add(x)
      uniq.append(x)
  return uniq


def main():
  ap = argparse.ArgumentParser(description="Generic OBJ→Kubric converter")
  ap.add_argument('--input_dir', nargs='+', required=True, help='OBJ files or folders to scan')
  ap.add_argument('--glob', default='**/*.obj', help='Glob used when an input is a folder')
  ap.add_argument('--out', required=True, help='Output directory for <asset_id>.tar.gz')
  ap.add_argument('--stages', nargs='+', default=['0','1','2','3','4','5','6'], help='Subset of stages to run')
  args = ap.parse_args()

  # logger setup
  logger.setLevel(logging.DEBUG)
  handler = logging.StreamHandler(sys.stdout)
  logger.addHandler(handler)

  stages = [int(s) for s in args.stages]
  out_dir = Path(args.out)
  out_dir.mkdir(parents=True, exist_ok=True)

  # obj_paths = [str(p) for p in pathlib.Path(args.input_dir).rglob('*.obj')]
  inputs = gather_inputs(args.input_dir, args.glob)

  if not inputs:
    logger.error("No OBJ inputs found.")
    sys.exit(2)

  logger.info(f"Found {len(inputs)} inputs")
  for src in inputs:
    logger.info(f"Converting: {src}")
    try:
      asset_id, tar_path = convert_one(src, out_dir, stages)
      logger.info(f"→ {asset_id}: {tar_path}")
    except Exception as e:
      logger.exception(f"Failed converting {src}: {e}")


if __name__ == '__main__':
  main()
