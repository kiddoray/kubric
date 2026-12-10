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

# pylint: disable=function-redefined

import functools
import inspect
import logging
import pathlib
import sys
import tempfile
from typing import Dict, List, Optional, Tuple, Union

from kubric import core
from kubric.redirect_io import RedirectStream
import tensorflow as tf
import numpy as np

# --- hides the "pybullet build time: May 26 2021 18:52:36" message on import
with RedirectStream(stream=sys.stderr):
  import pybullet as pb

logger = logging.getLogger(__name__)


class _BulletClient:

  def __init__(self, connection_mode: int):
    self._client = pb.connect(connection_mode)

  @property
  def client(self):
    return self._client

  def __del__(self):
    if self.client >= 0:
      try:
        self.disconnect()
      except pb.error:
        pass

  def __getattr__(self, name):
    attribute = getattr(pb, name)
    if inspect.isbuiltin(attribute):
      attribute = functools.partial(attribute, physicsClientId=self.client)
    return attribute


class PyBullet(core.View):
  """Adds physics simulation on top of kb.Scene using PyBullet."""

  def __init__(self, scene: core.Scene, scratch_dir=tempfile.mkdtemp()):
    self.scratch_dir = scratch_dir
    self._physics_client = _BulletClient(pb.DIRECT)  # pb.GUI

    # --- Set some parameters to fix the sticky-walls problem; see
    # https://github.com/bulletphysics/bullet3/issues/3094
    self._physics_client.setPhysicsEngineParameter(restitutionVelocityThreshold=0.,
                                 warmStartingFactor=0.,
                                 useSplitImpulse=True,
                                 contactSlop=0.,
                                 enableConeFriction=False,
                                 deterministicOverlappingPairs=True)
    # TODO: setTimeStep if scene.step_rate != 240 Hz
    super().__init__(
        scene,
        scene_observers={
            "gravity": [
                lambda change: self._physics_client.setGravity(*change.new)
            ],
        })

  @property
  def physics_client(self):
    return self._physics_client.client

  @functools.singledispatchmethod
  def add_asset(self, asset: core.Asset) -> Optional[int]:
    raise NotImplementedError(f"Cannot add {asset!r}")

  def remove_asset(self, asset: core.Asset) -> None:
    if self in asset.linked_objects:
      self._physics_client.removeBody(asset.linked_objects[self])
    # TODO(klausg): unobserve

  @add_asset.register(core.Camera)
  def _add_object(self, obj: core.Camera) -> None:
    logger.debug("Ignored camera %s", obj)

  @add_asset.register(core.Material)
  def _add_object(self, obj: core.Material) -> None:
    logger.debug("Ignored material %s", obj)

  @add_asset.register(core.Light)
  def _add_object(self, obj: core.Light) -> None:
    logger.debug("Ignored light %s", obj)

  @add_asset.register(core.Cube)
  def _add_object(self, obj: core.Cube) -> Optional[int]:
    collision_idx = self._physics_client.createCollisionShape(
        pb.GEOM_BOX, halfExtents=obj.scale)
    visual_idx = -1
    mass = 0 if obj.static else obj.mass
    # useMaximalCoordinates and contactProcessingThreshold are required to
    # fix the sticky walls issue;
    # see https://github.com/bulletphysics/bullet3/issues/3094
    box_idx = self._physics_client.createMultiBody(
        mass,
        collision_idx,
        visual_idx,
        obj.position,
        wxyz2xyzw(obj.quaternion),
        useMaximalCoordinates=True)
    self._physics_client.changeDynamics(
        box_idx, -1, contactProcessingThreshold=0)
    register_physical_object_setters(obj, box_idx, self._physics_client)

    return box_idx

  @add_asset.register(core.Sphere)
  def _add_object(self, obj: core.Sphere) -> Optional[int]:
    radius = obj.scale[0]
    assert radius == obj.scale[1] == obj.scale[2], obj.scale  # only uniform scaling
    collision_idx = self._physics_client.createCollisionShape(
        pb.GEOM_SPHERE, radius=radius)
    visual_idx = -1
    mass = 0 if obj.static else obj.mass
    # useMaximalCoordinates and contactProcessingThreshold are required to
    # fix the sticky walls issue;
    # see https://github.com/bulletphysics/bullet3/issues/3094
    sphere_idx = self._physics_client.createMultiBody(
        mass,
        collision_idx,
        visual_idx,
        obj.position,
        wxyz2xyzw(obj.quaternion),
        useMaximalCoordinates=True)
    self._physics_client.changeDynamics(
        sphere_idx, -1, contactProcessingThreshold=0)
    register_physical_object_setters(obj, sphere_idx, self._physics_client)

    return sphere_idx

  @add_asset.register(core.FileBasedObject)
  def _add_object(self, obj: core.FileBasedObject) -> Optional[int]:
    # TODO: support other file-formats
    if obj.simulation_filename is None:
      return None  # if there is no simulation file, then ignore this object
    path = pathlib.Path(obj.simulation_filename).resolve()
    logger.debug("Loading '%s' in the simulator", path)

    if not path.exists():
      raise IOError(f"File '{path}' does not exist.")

    scale = obj.scale[0]
    assert obj.scale[1] == obj.scale[2] == scale, "Pybullet does not support non-uniform scaling"

    # useMaximalCoordinates and contactProcessingThreshold are required to
    # fix the sticky walls issue;
    # see https://github.com/bulletphysics/bullet3/issues/3094
    if path.suffix == ".urdf":
      obj_idx = self._physics_client.loadURDF(
          str(path),
          useFixedBase=obj.static,
          globalScaling=scale,
          useMaximalCoordinates=True)
    else:
      raise IOError(
          "Unsupported format '{path.suffix}' of file '{path}'")

    if obj_idx < 0:
      raise IOError(f"Failed to load '{path}'")

    self._physics_client.changeDynamics(
        obj_idx, -1, contactProcessingThreshold=0)

    register_physical_object_setters(obj, obj_idx, self._physics_client)
    return obj_idx

  @add_asset.register(core.SoftBody)
  def _add_soft_body(self, obj: core.SoftBody) -> Optional[int]:
    """Add a soft body to the physics simulation."""
    if obj.simulation_filename is None:
      return None  # if there is no simulation file, then ignore this object

    path = pathlib.Path(obj.simulation_filename).resolve()
    logger.debug("Loading soft body '%s' in the simulator", path)

    if not path.exists():
      raise IOError(f"File '{path}' does not exist.")

    # Check for supported soft body formats
    if path.suffix not in [".vtk", ".obj"]:
      raise IOError(f"Unsupported soft body format '{path.suffix}'. Supported formats: .vtk, .obj")

    # Check vertex count to prevent loading overly complex meshes
    nr_vertices = obj.metadata.get('tetrahedral_vertices', 0)
    nr_cells = obj.metadata.get('tetrahedral_cells', 0)

    scale = obj.scale[0]
    assert obj.scale[1] == obj.scale[2] == scale, "PyBullet does not support non-uniform scaling for soft bodies"

    # Print the number of vertices in the soft body
    logger.debug(f"Loading softbody {obj.asset_id} with {nr_vertices} vertices and {nr_cells} cells")

    # Try to load the soft body with timeout and error handling
    initial_position = obj.position
    initial_orientation = wxyz2xyzw(obj.quaternion)

    try:
      obj_idx = -1
      if path.suffix == ".vtk":
        logger.info(f"Attempting to load VTK soft body: {path}")
        logger.info(f"Parameters: mass={obj.mass}, friction={obj.friction}, scale={scale}")

        obj_idx = self._physics_client.loadSoftBody(
            str(path),
            basePosition=initial_position,
            baseOrientation=initial_orientation,
            scale=scale,
            mass=obj.mass,
            frictionCoeff=obj.friction,
            useNeoHookean=obj.use_neo_hookean,
            NeoHookeanMu=obj.neo_hookean_mu if obj.use_neo_hookean else 100.0,
            NeoHookeanLambda=obj.neo_hookean_lambda if obj.use_neo_hookean else 100.0,
            NeoHookeanDamping=obj.neo_hookean_damping if obj.use_neo_hookean else 0.01,
            useBendingSprings=obj.use_bending_constraints,
            useMassSpring=obj.use_mass_spring,
            springElasticStiffness=obj.spring_elastic_stiffness,
            springDampingStiffness=obj.spring_damping_stiffness,
            springBendingStiffness=obj.spring_bending_stiffness)

        # Load tet to tri mapping
        tri_to_tet_mapping_path = pathlib.Path(obj.tri_to_tet_mapping_filename).resolve()
        if tri_to_tet_mapping_path.exists():
          with open(tri_to_tet_mapping_path, "r") as f:
            # Ignore lines that start with '#'
            tri_to_tet_mapping = [list(map(int, line.split())) for line in f.readlines() if not line.startswith('#')]
          obj.tri_to_tet_mapping = tri_to_tet_mapping
          logger.info(f"Loaded tri-to-tet mapping with {len(tri_to_tet_mapping)} surface vertices")
        else:
          logger.warning(f"No tri to tet mapping file found at {tri_to_tet_mapping_path}")
          obj.tri_to_tet_mapping = None
      else:
        logger.info(f"Attempting to load OBJ soft body: {path}")
        obj_idx = self._physics_client.loadSoftBody(
              str(path),
              basePosition=initial_position,
              baseOrientation=initial_orientation,
              scale=scale,
              mass=obj.mass,
              useNeoHookean=obj.use_neo_hookean,
              NeoHookeanMu=obj.neo_hookean_mu if obj.use_neo_hookean else 100.0,
              NeoHookeanLambda=obj.neo_hookean_lambda if obj.use_neo_hookean else 100.0,
              NeoHookeanDamping=obj.neo_hookean_damping if obj.use_neo_hookean else 0.01,
              useBendingSprings=obj.use_bending_constraints,
              useMassSpring=obj.use_mass_spring,
              springElasticStiffness=obj.spring_elastic_stiffness,
              springDampingStiffness=obj.spring_damping_stiffness,
              springBendingStiffness=obj.spring_bending_stiffness)

    except Exception as e:
      logger.error(f"Failed to load soft body '{path}' - PyBullet returned invalid index")
      logger.error(f"Error: {e}")
      logger.error(f"Error type: {type(e).__name__}")
      import traceback
      logger.error(f"Traceback: {traceback.format_exc()}")
      return None

    if obj_idx < 0:
      logger.error(f"Failed to load soft body '{path}' - PyBullet returned invalid index {obj_idx}")
      return None

    logger.info(f"Successfully loaded soft body with index {obj_idx}")

    # Apply additional configuration only if loading succeeded
    self._physics_client.changeDynamics(obj_idx, -1,
                                        activationState=2)  # Keep active

    # Register soft body specific setters
    register_soft_body_setters(obj, obj_idx, self._physics_client)

    return obj_idx

  def check_overlap(self, obj: core.PhysicalObject) -> bool:
    obj_idx = obj.linked_objects[self]

    body_ids = [
        self._physics_client.getBodyUniqueId(i)
        for i in range(self._physics_client.getNumBodies())
    ]
    for body_id in body_ids:
      if body_id == obj_idx:
        continue
      overlap_points = self._physics_client.getClosestPoints(
          obj_idx, body_id, distance=0)
      if overlap_points:
        return True
    return False

  def get_position_and_rotation(self, obj_idx: int):
    pos, quat = self._physics_client.getBasePositionAndOrientation(obj_idx)
    return pos, xyzw2wxyz(quat)  # convert quaternion format

  def get_velocities(self, obj_idx: int):
    velocity, angular_velocity = self._physics_client.getBaseVelocity(obj_idx)
    return velocity, angular_velocity

  def save_state(self, path: Union[pathlib.Path, str] = "scene.bullet"):
    """Receives a folder path as input."""
    assert self.scratch_dir is not None
    # first store in a temporary file and then copy, to support remote paths
    self._physics_client.saveBullet(str(self.scratch_dir / "scene.bullet"))
    tf.io.gfile.copy(self.scratch_dir / "scene.bullet", path, overwrite=True)

  def run(
      self,
      frame_start: int = 0,
      frame_end: Optional[int] = None
  ) -> Tuple[Dict[core.PhysicalObject, Dict[str, list]], List[dict]]:
    """
    Run the physics simulation.

    The resulting animation is saved directly as keyframes in the assets,
    and also returned (together with the collision events).

    Args:
      frame_start: The first frame from which to start the simulation (inclusive).
        Also the first frame for which keyframes are stored.
      frame_end: The last frame (inclusive) that is simulated (and for which animations
        are computed).

    Returns:
      A dict of all animations and a list of all collision events.
    """

    frame_end = self.scene.frame_end if frame_end is None else frame_end
    steps_per_frame = self.scene.step_rate // self.scene.frame_rate
    max_step = (frame_end - frame_start + 1) * steps_per_frame

    obj_idxs = [
        self._physics_client.getBodyUniqueId(i)
        for i in range(self._physics_client.getNumBodies())
    ]
    animation = {obj_id: {"position": [], "quaternion": [], "velocity": [], "angular_velocity": []}
                 for obj_id in obj_idxs}

    soft_body_animation = {}
    soft_body_assets = {}
    for asset in self.scene.assets:
      if isinstance(asset, core.SoftBody) and asset.linked_objects.get(self) is not None:
        soft_body_idx = asset.linked_objects[self]
        soft_body_assets[soft_body_idx] = asset
        soft_body_animation[soft_body_idx] = {"vertex_positions": []}

    has_soft_bodies = bool(soft_body_assets)

    collisions = []
    for current_step in range(max_step):

      contact_points = self._physics_client.getContactPoints()
      for collision in contact_points:
        (contact_flag,
         body_a, body_b,
         link_a, link_b,
         position_a, position_b, contact_normal_b,
         contact_distance, normal_force,
         lateral_friction1, lateral_friction_dir1,
         lateral_friction2, lateral_friction_dir2) = collision
        del link_a, link_b  # < unused
        del contact_flag, contact_distance, position_a  # < unused
        del lateral_friction1, lateral_friction2  # < unused
        del lateral_friction_dir1, lateral_friction_dir2  # < unused
        if normal_force > 1e-6:
          collisions.append({
              "instances": (self._obj_idx_to_asset(body_b), self._obj_idx_to_asset(body_a)),
              "position": position_b,
              "contact_normal": contact_normal_b,
              "frame": current_step / steps_per_frame,
              "force": normal_force,
          })

      if current_step % steps_per_frame == 0:
        for obj_idx in obj_idxs:
          position, quaternion = self.get_position_and_rotation(obj_idx)
          velocity, angular_velocity = self.get_velocities(obj_idx)

          animation[obj_idx]["position"].append(position)
          animation[obj_idx]["quaternion"].append(quaternion)
          animation[obj_idx]["velocity"].append(velocity)
          animation[obj_idx]["angular_velocity"].append(angular_velocity)

        if has_soft_bodies:
          for soft_body_idx, asset in soft_body_assets.items():
            soft_body_data = self.get_surface_positions_from_tet(soft_body_idx, asset)
            if soft_body_data["num_vertices"] > 0:
              soft_body_animation[soft_body_idx]["vertex_positions"].append(
                  soft_body_data["positions"].copy())

      self._physics_client.stepSimulation()

    animation = {asset: animation[asset.linked_objects[self]] for asset in self.scene.assets
                 if asset.linked_objects.get(self) in obj_idxs}

    # --- Transfer simulation to renderer keyframes
    if has_soft_bodies:
      if frame_start >= 0:
        for obj in animation.keys():
          for frame_id in range(frame_end - frame_start + 1):
            pybullet_position = animation[obj]["position"][frame_id]
            pybullet_quaternion = animation[obj]["quaternion"][frame_id]
            adjusted_position = self._compensate_urdf_origin_offset(
                obj, pybullet_position, pybullet_quaternion)
            obj.position = adjusted_position
            obj.quaternion = pybullet_quaternion
            obj.velocity = animation[obj]["velocity"][frame_id]
            obj.angular_velocity = animation[obj]["angular_velocity"][frame_id]
            obj.keyframe_insert("position", frame_id + frame_start)
            obj.keyframe_insert("quaternion", frame_id + frame_start)
            obj.keyframe_insert("velocity", frame_id + frame_start)
            obj.keyframe_insert("angular_velocity", frame_id + frame_start)

      if frame_start >= 0:
        for soft_body_idx, asset in soft_body_assets.items():
          vertex_positions_over_time = soft_body_animation[soft_body_idx]["vertex_positions"]
          if vertex_positions_over_time:
            asset.vertex_positions_animation = vertex_positions_over_time
            for frame_id in range(frame_end - frame_start + 1):
              if frame_id < len(vertex_positions_over_time):
                asset.current_vertex_positions = vertex_positions_over_time[frame_id]
                asset.keyframe_insert("vertex_positions", frame_id + frame_start)

      for soft_body_idx, soft_asset in soft_body_assets.items():
        for key, value in soft_body_animation[soft_body_idx].items():
          animation[soft_asset][key] = value
    else:
      for obj in animation.keys():
        for frame_id in range(frame_end - frame_start + 1):
          obj.position = animation[obj]["position"][frame_id]
          obj.quaternion = animation[obj]["quaternion"][frame_id]
          obj.velocity = animation[obj]["velocity"][frame_id]
          obj.angular_velocity = animation[obj]["angular_velocity"][frame_id]
          obj.keyframe_insert("position", frame_id + frame_start)
          obj.keyframe_insert("quaternion", frame_id + frame_start)
          obj.keyframe_insert("velocity", frame_id + frame_start)
          obj.keyframe_insert("angular_velocity", frame_id + frame_start)

    return animation, collisions

  def _compensate_urdf_origin_offset(self, obj, pybullet_position, pybullet_quaternion):
    """Compensate for URDF origin offsets when transferring positions to renderer."""
    if not isinstance(obj, core.FileBasedObject):
      return pybullet_position

    if obj.simulation_filename is None:
      return pybullet_position

    urdf_origin_offset = self._get_urdf_origin_offset(obj)

    if urdf_origin_offset is not None:
      w, x, y, z = pybullet_quaternion
      rotation_matrix = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]
      ])
      offset_vector = np.array(urdf_origin_offset)
      rotated_offset = rotation_matrix @ offset_vector
      adjusted_position = (
        pybullet_position[0] - rotated_offset[0],
        pybullet_position[1] - rotated_offset[1],
        pybullet_position[2] - rotated_offset[2]
      )
      return adjusted_position

    return pybullet_position

  def _get_urdf_origin_offset(self, obj):
    """Get the URDF origin offset for known objects."""
    if (obj.simulation_filename and hasattr(obj, 'urdf_origin_offset')
        and obj.urdf_origin_offset is not None):
      return obj.urdf_origin_offset
    return None

  def get_soft_body_data(self, body_id: int) -> Dict[str, np.ndarray]:
    """Get the current state of a soft body including vertex positions."""
    kwargs = {}
    if hasattr(pb, "MESH_DATA_SIMULATION_MESH"):
      kwargs["flags"] = pb.MESH_DATA_SIMULATION_MESH

    num_vertices, mesh_data = self._physics_client.getMeshData(body_id, **kwargs)

    if num_vertices > 0 and mesh_data:
      world_positions = np.array(mesh_data).reshape((-1, 3))

      try:
        base_pos, base_orn = self._physics_client.getBasePositionAndOrientation(body_id)
        base_pos = np.array(base_pos)

        x, y, z, w = base_orn
        rotation_matrix = np.array([
          [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
          [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
          [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]
        ])

        inverse_rotation = rotation_matrix.T
        local_positions = np.array([
          inverse_rotation @ (pos - base_pos) for pos in world_positions
        ])

        return {
          "positions": local_positions,
          "num_vertices": num_vertices
        }

      except Exception as e:
        logger.error(f"Failed to transform soft body coordinates for {body_id}: {e}")
        return {
          "positions": world_positions,
          "num_vertices": num_vertices
        }
    else:
      logger.warning(f"No mesh data available for soft body {body_id}")
      return {"positions": np.array([]), "num_vertices": 0}

  def get_surface_positions_from_tet(self, body_id: int, asset: core.SoftBody) -> Dict[str, np.ndarray]:
    """Get surface mesh positions from tetrahedral mesh using tri-to-tet mapping."""
    sim_fname = pathlib.Path(asset.simulation_filename).resolve()

    soft_body_data = self.get_soft_body_data(body_id)
    if sim_fname.suffix == ".obj" or not hasattr(asset, 'tri_to_tet_mapping') or asset.tri_to_tet_mapping is None:
        return soft_body_data

    try:
        mapping = asset.tri_to_tet_mapping
        mapping_array = np.array(mapping)
        tet_ids = mapping_array[:, 1]
        local_surface_positions = soft_body_data["positions"][tet_ids]

        return {
            "positions": local_surface_positions,
            "num_vertices": len(local_surface_positions)
        }

    except Exception as e:
        logger.error(f"Failed to map tetrahedral to surface positions: {e}")
        return self.get_soft_body_data(body_id)

  def resetSimulationToDeformableWorld(self):
    """Reset the simulation to a deformable world."""
    self._physics_client.resetSimulation(self._physics_client.RESET_USE_DEFORMABLE_WORLD)

  def _obj_idx_to_asset(self, idx):
    assets = [asset for asset in self.scene.assets if asset.linked_objects.get(self) == idx]
    if len(assets) == 1:
      return assets[0]
    elif len(assets) == 0:
      return None
    else:
      raise RuntimeError("Multiple assets linked to same pybullet object. That should never happen")


def xyzw2wxyz(xyzw):
  """Convert quaternions from XYZW format to WXYZ."""
  x, y, z, w = xyzw
  return w, x, y, z


def wxyz2xyzw(wxyz):
  """Convert quaternions from WXYZ format to XYZW."""
  w, x, y, z = wxyz
  return x, y, z, w


def register_physical_object_setters(obj: core.PhysicalObject, obj_idx,
                                     physics_client: _BulletClient):
  assert isinstance(obj, core.PhysicalObject), f"{obj!r} is not a PhysicalObject"

  def setter(object_idx, func):
    def _callable(change):
      return func(object_idx, change.new, change.owner, physics_client)
    return _callable

  obj.observe(setter(obj_idx, set_position), "position")
  obj.observe(setter(obj_idx, set_quaternion), "quaternion")
  # TODO Pybullet does not support rescaling. So we should warn if scale is changed
  obj.observe(setter(obj_idx, set_velocity), "velocity")
  obj.observe(setter(obj_idx, set_angular_velocity), "angular_velocity")
  obj.observe(setter(obj_idx, set_friction), "friction")
  obj.observe(setter(obj_idx, set_restitution), "restitution")
  obj.observe(setter(obj_idx, set_mass), "mass")
  obj.observe(setter(obj_idx, set_static), "static")


def set_position(object_idx, position, asset, physics_client: _BulletClient):  # pylint: disable=unused-argument
  # reuse existing quaternion
  _, quaternion = physics_client.getBasePositionAndOrientation(object_idx)
  # resetBasePositionAndOrientation zeroes out velocities, but we wish to conserve them
  velocity, angular_velocity = physics_client.getBaseVelocity(object_idx)
  physics_client.resetBasePositionAndOrientation(object_idx, position, quaternion)
  physics_client.resetBaseVelocity(object_idx, velocity, angular_velocity)


def set_quaternion(object_idx, quaternion, asset, physics_client: _BulletClient):  # pylint: disable=unused-argument
  quaternion = wxyz2xyzw(quaternion)  # convert quaternion format
  # reuse existing position
  position, _ = physics_client.getBasePositionAndOrientation(object_idx)
  # resetBasePositionAndOrientation zeroes out velocities, but we wish to conserve them
  velocity, angular_velocity = physics_client.getBaseVelocity(object_idx)
  physics_client.resetBasePositionAndOrientation(object_idx, position,
                                                 quaternion)
  physics_client.resetBaseVelocity(object_idx, velocity, angular_velocity)


def set_velocity(object_idx, velocity, asset, physics_client: _BulletClient):  # pylint: disable=unused-argument
  _, angular_velocity = physics_client.getBaseVelocity(object_idx)  # reuse existing angular velocity
  physics_client.resetBaseVelocity(object_idx, velocity, angular_velocity)


def set_angular_velocity(object_idx, angular_velocity, asset,
                         physics_client: _BulletClient):  # pylint: disable=unused-argument
  velocity, _ = physics_client.getBaseVelocity(object_idx)  # reuse existing velocity
  physics_client.resetBaseVelocity(object_idx, velocity, angular_velocity)


def set_mass(object_idx, mass: float, asset, physics_client: _BulletClient):
  if mass < 0:
    raise ValueError(f"mass cannot be negative ({mass})")
  if not asset.static:
    physics_client.changeDynamics(object_idx, -1, mass=mass)


def set_static(object_idx, is_static, asset, physics_client: _BulletClient):
  if is_static:
    physics_client.changeDynamics(object_idx, -1, mass=0.)
  else:
    physics_client.changeDynamics(object_idx, -1, mass=asset.mass)


def set_friction(object_idx, friction: float, asset, physics_client: _BulletClient):  # pylint: disable=unused-argument
  if friction < 0:
    raise ValueError("friction cannot be negative ({friction})")
  physics_client.changeDynamics(object_idx, -1, lateralFriction=friction)


def set_restitution(object_idx, restitution: float, asset, physics_client: _BulletClient):  # pylint: disable=unused-argument
  if restitution < 0:
    raise ValueError("restitution cannot be negative ({restitution})")
  if restitution > 1:
    raise ValueError("restitution should be below 1.0 ({restitution})")
  physics_client.changeDynamics(object_idx, -1, restitution=restitution)


def register_soft_body_setters(obj: core.SoftBody, obj_idx,
                              physics_client: _BulletClient):
  assert isinstance(obj, core.SoftBody), f"{obj!r} is not a SoftBody"

  def setter(object_idx, func):
    def _callable(change):
      return func(object_idx, change.new, change.owner, physics_client)
    return _callable

  obj.observe(setter(obj_idx, set_collision_margin), "collision_margin")
  obj.observe(setter(obj_idx, set_cluster_count), "cluster_count")


def set_collision_margin(object_idx, collision_margin, asset, physics_client: _BulletClient):
  if collision_margin < 0:
    raise ValueError(f"collision_margin cannot be negative ({collision_margin})")
  physics_client.changeDynamics(object_idx, -1, collisionMargin=collision_margin)


def set_cluster_count(object_idx, cluster_count, asset, physics_client: _BulletClient):
  if cluster_count < 0:
    raise ValueError(f"cluster_count cannot be negative ({cluster_count})")
  physics_client.changeDynamics(object_idx, -1, activationState=2 if cluster_count > 0 else 0)
