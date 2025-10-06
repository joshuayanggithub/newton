# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

###########################################################################
# Example Sim Robot Manipulating Cloth
#
# This simulation demonstrates twisting a coupled robot-cloth simulation
# using the VBD solver for the cloth and Featherstone for the robot,
# showcasing its ability to handle complex contacts while ensuring it
# remains intersection-free.
#
###########################################################################

from __future__ import annotations

import math

import numpy as np
from sklearn.decomposition import PCA
import warp as wp
from pxr import Usd, UsdGeom

import newton
import newton.examples
import newton.geometry

import newton.utils
from newton import Model, ModelBuilder, State, eval_fk
from newton.solvers import SolverFeatherstone, SolverVBD
from newton.utils import transform_twist
import trimesh

import torch, os, yaml
from scipy.spatial import KDTree


def allclose(a: wp.vec3, b: wp.vec3, rtol=1e-5, atol=1e-8):
    """Check if two vec3 are close to each other within a tolerance"""
    return (
        wp.abs(a[0] - b[0]) <= (atol + rtol * wp.abs(b[0]))
        and wp.abs(a[1] - b[1]) <= (atol + rtol * wp.abs(b[1]))
        and wp.abs(a[2] - b[2]) <= (atol + rtol * wp.abs(b[2]))
    )

def vec_rotation(x: float, y: float, z: float) -> wp.transform:
    """Convert plane coordinates given by the plane normal and its offset along the normal to a transform."""
    normal = wp.normalize(wp.vec3(x, y, z))
    if allclose(normal, wp.vec3(0.0, 0.0, 1.0)):
        # no rotation necessary
        return wp.quat(0.0, 0.0, 0.0, 1.0)
    elif allclose(normal, wp.vec3(0.0, 0.0, -1.0)):
        # 180 degree rotation around x-axis
        return wp.quat(1.0, 0.0, 0.0, 0.0)
    else:
        c = wp.cross(wp.vec3(0.0, 0.0, 1.0), normal)
        angle = wp.asin(wp.length(c))
        # adjust for arcsin ambiguity
        if wp.dot(normal, wp.vec3(0.0, 0.0, 1.0)) < 0:
            angle = wp.pi - angle
        axis = c / wp.length(c)
        return wp.quat_from_axis_angle(axis, angle)


def combined_rotation(z_rotation_angle=0.0):
    # Original downward and Y rotations
    downward_quat = vec_rotation(0.0, -1.0, 0.0)
    y_rotation_quat = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -math.pi/4)

    z_rotation_quat = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), z_rotation_angle)

    # Combine all rotations: apply in order
    combined_quat = z_rotation_quat * y_rotation_quat * downward_quat


    # downward_quat = vec_rotation(0.0, -1.0, 0.0)
    
    # # Second: 90° clockwise around Y-axis
    # y_rotation_quat = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -math.pi/4)  # negative for clockwise
    
    # Combine: apply downward first, then Y rotation
    # combined_quat = y_rotation_quat * downward_quat
    
    return combined_quat

@wp.kernel
def compute_ee_delta(
    body_q: wp.array(dtype=wp.transform),
    offset: wp.transform,
    body_id: int,
    bodies_per_env: int,
    target: wp.transform,
    # outputs
    ee_delta: wp.array(dtype=wp.spatial_vector),
):
    """Warp Kernel to compute the pose difference between the end effector and a target pose to store in 6-dim warp float"""

    env_id = wp.tid()
    tf = body_q[bodies_per_env * env_id + body_id] * offset

    pos = wp.transform_get_translation(tf)
    pos_des = wp.transform_get_translation(target)

    pos_diff = pos_des - pos
    rot = wp.transform_get_rotation(tf)
    rot_des = wp.transform_get_rotation(target)
    ang_diff = rot_des * wp.quat_inverse(rot)

    # compute pose difference between end effector and target
    ee_delta[env_id] = wp.spatial_vector(ang_diff[0], ang_diff[1], ang_diff[2], pos_diff[0], pos_diff[1], pos_diff[2])


def compute_body_jacobian(
    model: Model,
    joint_q: wp.array,
    joint_qd: wp.array,
    body_id: int | str,  # Can be either body index or body name
    offset: wp.transform | None = None,
    velocity: bool = True,
    include_rotation: bool = False,
):
    """"""

    if isinstance(body_id, str):
        body_id = model.body_name.get(body_id) # if we inputted body name, convert ot body_id from model
    if offset is None:
        offset = wp.transform_identity()

    joint_q.requires_grad = True
    joint_qd.requires_grad = True

    if velocity:

        @wp.kernel
        def compute_body_out(body_qd: wp.array(dtype=wp.spatial_vector), body_out: wp.array(dtype=float)):
            # TODO verify transform twist
            """"""

            mv = transform_twist(offset, body_qd[body_id]) #transform body_qd velocity (twist) from one coordinate frame to another using wp.transform

            if wp.static(include_rotation):
                for i in range(6):
                    body_out[i] = mv[i]
            else:
                for i in range(3):
                    body_out[i] = mv[3 + i]

        in_dim = model.joint_dof_count
        out_dim = 6 if include_rotation else 3 #not sure why 6
    else:

        @wp.kernel
        def compute_body_out(body_q: wp.array(dtype=wp.transform), body_out: wp.array(dtype=float)):
            tf = body_q[body_id] * offset
            if wp.static(include_rotation):
                for i in range(7):
                    body_out[i] = tf[i]
            else:
                for i in range(3):
                    body_out[i] = tf[i]

        in_dim = model.joint_coord_count
        out_dim = 7 if include_rotation else 3


    out_state = model.state(requires_grad=True)
    body_out = wp.empty(out_dim, dtype=float, requires_grad=True)
    tape = wp.Tape()

    with tape:
        eval_fk( #runs forward kinematics updating with joint_q and joint_qd
            model,
            joint_q,
            joint_qd,
            out_state,
        )

        wp.launch(compute_body_out, 1, inputs=[out_state.body_qd if velocity else out_state.body_q], outputs=[body_out])

    def onehot(i):
        x = np.zeros(out_dim, dtype=np.float32)
        x[i] = 1.0
        return wp.array(x)

    #jacobian of end effector velocity qd (out_dim) with respect to all joint velocities qd (in_dim)
    J = np.empty((out_dim, in_dim), dtype=wp.float32)

    for i in range(out_dim):
        tape.backward(grads={body_out: onehot(i)})
        J[i] = joint_qd.grad.numpy() if velocity else joint_q.grad.numpy()
        tape.zero()
    return J.astype(np.float32)

class ActionPrimitives:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        
        #its actually necessary to include a default positon that it ends too. Not super necessary but follows the same thing done in cloth_funnel video demos
        self.init_picker_pos_right = torch.tensor([-10.0, 17.0 - 10.0, 0.0], dtype=torch.float32)
        self.init_picker_pos_left = torch.tensor([+10.0, 17.0 - 10.0, 0.0], dtype=torch.float32)

        self.lift_height = 25.0 - 10.0  # cm, height to lift the cloth during pick and place
        # hmm could take some experimenting but not a big deal

        # timesteps for each stage of pick and place primitive
        self.pick_and_place_steps = [
            80,  # prepick (like posiiton above)
            120,   # pick
            100,   # pick
            150,   # prepick
            150,  #  place/preplace
            80,   # place/preplace
            # 50,  # release
            50,   # init
        ]

    def pick_and_place_primitive(self, p1, p2, is_right, prepick_height, lift_height=None):
        pick_pos = torch.tensor(p1, dtype=torch.float32)
        place_pos = torch.tensor(p2, dtype=torch.float32)

        # by default equate the 2
        if lift_height is None:
            lift_height = prepick_height

        acts_primitives = pick_and_place_primitive(
            pick_pos,
            place_pos,
            (self.init_picker_pos_right if is_right else self.init_picker_pos_left),
            prepick_height,
            lift_height
        )

        stage_steps = self.pick_and_place_steps

        assert len(acts_primitives) == len(stage_steps)

        return acts_primitives, stage_steps
    
# @torch.jit.script
def pick_and_place_primitive(
    pick_pos,
    place_pos,
    init_pos,
    prepick_height: float,
    lift_height: float,
): 

    #first lets not do batch or num of pick/place yet
    # B = pick_pos.shape[0] #batch size is just 1 
    # N = pick_pos.shape[1] #num of pick/place is still just 1 for us
    device = pick_pos.device

    # binary whether to open or close the gripper
    acts_attach_unpick = torch.tensor([-1.0])
    acts_attach_pick = torch.tensor([1.0])

    prepick_pos = torch.tensor([
        float(pick_pos[0].item()),
        prepick_height,
        float(pick_pos[2].item()),
    ])
    
    lift_pos = torch.tensor([
        float(pick_pos[0].item()),
        lift_height,
        float(pick_pos[2].item()),
    ])

    preplace_pos = torch.tensor([
        float(place_pos[0].item()),
        prepick_height/2,
        float(place_pos[2].item()),
    ])


    release_angle = math.pi/4  # 60 degrees wrt to poistive y axis
    release_dist = 20.0

    preplace_flat_pos = torch.tensor([
        float(place_pos[0].item()),
        prepick_height + 8.0,  #height compensated when dipping to flat angle
        float(place_pos[2].item()),
    ])


    # offset from preplace_pos
    dy = -release_dist * math.sin(release_angle)
    dz = -release_dist * math.cos(release_angle)

    release_pos = torch.tensor([
        float(preplace_pos[0].item()),
        float(preplace_pos[1].item()) + dy,
        float(preplace_pos[2].item()) + dz,
    ])

    # Create action sequence (each action is (4, ): [x, y, z, gripper])

    #original movement is prepick -> pick -> prepick -> preplace -> place -> preplace
    #its better to duplicate steps to allow time for grippper to open/close
    # last step allows cloth to settle

    x_gripper_flat = torch.tensor([0.0])
    x_gripper_release = torch.tensor([release_angle]) 

    acts_pick_and_place = [
        torch.cat([prepick_pos, x_gripper_flat, acts_attach_unpick], dim=0), #prepick, gripper open
        torch.cat([pick_pos, x_gripper_flat, acts_attach_unpick], dim=0), #pick gripper open
        torch.cat([pick_pos, x_gripper_flat, acts_attach_pick], dim=0), #pick gripper close
        torch.cat([lift_pos, x_gripper_flat, acts_attach_pick], dim=0), #prepick/lift gripper close
        torch.cat([preplace_pos, x_gripper_flat, acts_attach_pick], dim=0), #preplace  gripper close
        torch.cat([preplace_flat_pos, x_gripper_release, acts_attach_unpick], dim=0), #preplace gripper open
        # torch.cat([release_pos, x_gripper_release, acts_attach_unpick], dim=0), #allow cloth to settle by moving away a bit, gripper open
        torch.cat([init_pos, x_gripper_flat, acts_attach_unpick], dim=0), #init pos gripper open
    ]
    return acts_pick_and_place

    #         [3, 0.31, 0.12, 0.60, *vec_rotation(0.0, -1.0, 0.0), clamp_open_activation_val],
    #         [2, 0.31, 0.12, 0.60, *vec_rotation(0.0, -1.0, 0.0), clamp_close_activation_val],
    #         [2, 0.26, 0.16, 0.60, *vec_rotation(0.0, -1.0, 0.0), clamp_close_activation_val],
    #         [2, 0.12, 0.21, 0.60, *vec_rotation(0.0, -1.0, 0.0), clamp_close_activation_val],
    #         [3, -0.06, 0.21, 0.60, *vec_rotation(0.0, -1.0, 0.0), clamp_close_activation_val],
    #         [1, -0.06, 0.21, 0.60, *vec_rotation(0.0, -1.0, 0.0), clamp_open_activation_val],

class Example:
    def __init__(
        self,
        stage_path: str | None = "example_robot_manipulating_cloth_heuristic.usd",
        num_frames: int | None = None,
        cloth_name: str | None = None,
        device: str = "cuda:0",
    ):
        self.stage_path = stage_path

        self.action_primitive_maker = ActionPrimitives()

        # swap between cuda 1 and cuda 0
        wp.set_device(device)

        # self.device = wp.get_device()
        self.cuda_graph = None
        self.use_cuda_graph = wp.get_device().is_cuda
        self.add_cloth = True
        self.add_robot = True

        # parameters
        #   simulation
        self.num_substeps = 15
        self.iterations = 5
        self.fps = 60
        self.frame_dt = 1 / self.fps
        self.sim_dt = self.frame_dt / self.num_substeps
        self.up_axis = "Y"

        self.cur_frame = 0

        #   contact
        #       body-cloth contact

        #0-100 run: particle radius 0.55
        #100-85 run: particle radius 0.85
        self.cloth_particle_radius = 0.4
        self.cloth_body_contact_margin = 1.0
        #       self-contact
        self.self_contact_radius = 0.2
        self.self_contact_margin = 0.2

        self.soft_contact_ke = 1e4
        self.soft_contact_kd = 2e-3

        self.robot_friction = 1.0
        self.table_friction = 0.6 # 0.5
        self.self_contact_friction = 0.25 

        #example_cloth parameters
        # tri_ke=1e4,
        # tri_ka=1e4,
        # tri_kd=1e-5,
        # edge_ke=100,

        #   elasticity 
        self.tri_ke = 1e3
        self.tri_ka = 1e3
        self.tri_kd = 1.5e-6

        self.bending_ke = 10
        self.bending_kd = 1e-4

        self.gravity = -1000.0  # cm/s^2

        # parameters for the table 
        self.transform_down = -10.0
        self.table_width = 80
        self.table_length = 100
        self.table_height = 20

        self.builder = ModelBuilder(up_axis=self.up_axis, gravity=self.gravity)  #we only have one modelbuilder
        self.soft_contact_max = 1000000

        if self.add_robot:  # i guess its easier to just separate logic
            articulation_builder = ModelBuilder(up_axis=self.up_axis, gravity=self.gravity)
            self.create_articulation(articulation_builder)

            xform = wp.transform(wp.vec3(0), wp.quat_identity())
            self.builder.add_builder(articulation_builder, xform, separate_collision_group=False)
            self.bodies_per_env = articulation_builder.body_count
            self.dof_q_per_env = articulation_builder.joint_coord_count
            self.dof_qd_per_env = articulation_builder.joint_dof_count

        # add a table
        table_cfg = ModelBuilder.ShapeConfig()
        table_cfg.mu = self.table_friction
        self.builder.add_shape_box(
            -1,
              wp.transform(wp.vec3(0, 0 + self.transform_down, 0), wp.quat_identity()), 
              hx=self.table_length/2, hy=self.table_height/2, hz=self.table_width/2,
              cfg =table_cfg
              )

        # add the T-shirt

        self.cloth_name = cloth_name

        self.cloth_path = os.path.join(
            "/scratch/joshuaya/GarmentCodeData/garments_5000_1",
            "default_body",
            self.cloth_name,
        )

        mesh_path = os.path.join(
            self.cloth_path,
            f"{self.cloth_name}_sim.ply"
        )


        mesh = trimesh.load(mesh_path)

        if hasattr(mesh, "geometry"):
            print("multiple geometries")

        #we have to load the mesh originally (untransformed) to find the keypoints first
        mesh_points = np.array(mesh.vertices, dtype=np.float32)
        mesh_indices = np.array(mesh.faces.flatten(), dtype=np.int32)

        print(len(mesh_points), "vertices originally")

        self.v_map = self.v_id_map(mesh_points)
        print(f"found {max(self.v_map)+1} unique vertices from {len(mesh_points)} vertices")

        #remove duplicate vertices
        unqiue_vert_ind = list(filter(lambda i: i == 0 or self.v_map[i] != self.v_map[i-1], range(len(mesh_points))))
        unqiue_verts = [mesh_points[i] for i in unqiue_vert_ind]
                              
        mesh_points = np.array(unqiue_verts, dtype=np.float32)
        mesh_indices = np.array([self.v_map[i] for i in mesh_indices], dtype=np.int32)
        
        #find the corresponding keypoints from segmentation file, before applying any scaling or rotation
        self.load_keypoints_from_segmentation(meshpoints=mesh_points, indices=mesh_indices)

        #then finally apply the scaling:
        #apply the rotation matrix
        angle = np.radians(90)
        rotation_matrix = trimesh.transformations.rotation_matrix(angle, [1, 0, 0])
        mesh.apply_transform(rotation_matrix)
        # mesh.export(newton.examples.get_asset("temp.ply"))

        # (mesh_points, mesh_indices) = newton._src.geometry.utils.load_mesh(newton.examples.get_asset("temp.ply"))
        # # pass vertices and faces directly to get transformed points
        mesh_points = np.array(mesh.vertices, dtype=np.float32)
        mesh_indices = np.array(mesh.faces.flatten(), dtype=np.int32)

        #redo the remove of duplicate vertices
        unqiue_vert_ind = list(filter(lambda i: i == 0 or self.v_map[i] != self.v_map[i-1], range(len(mesh_points))))
        unqiue_verts = [mesh_points[i] for i in unqiue_vert_ind]
                              
        mesh_points = np.array(unqiue_verts, dtype=np.float32)
        mesh_indices = np.array([self.v_map[i] for i in mesh_indices], dtype=np.int32)
        print(type(mesh_indices), mesh_indices.shape, mesh_indices[0])


        vertices = [wp.vec3(v) for v in mesh_points]

        self.center_cloth(mesh_points)

        print(f"centered cloth at x: {self.mean_x}, y: {self.mean_y}, z: {self.mean_z} with min z: {self.min_z}")

        # vertices = [wp.vec3(v[0]-self.mean_x, v[1]-self.min_y + self.transform_down + 7, v[2]-self.mean_z) for v in mesh_points]

        self.is_right_arm_folded = False 
        self.is_left_arm_folded = False

        if self.add_cloth:
            self.builder.add_cloth_mesh(
                vertices=vertices,
                indices=mesh_indices,
                rot=wp.quat_identity(),
                # rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), np.pi / 2),
                pos=wp.vec3(-self.mean_x, -self.min_y + self.transform_down + 7, -self.mean_z),
                # pos=wp.vec3(0.0, 0.0, 0.0),
                vel=wp.vec3(0.0, 0.0, 0.0),
                density=0.01,
                scale=self.scaled_width,
                tri_ke=self.tri_ke,
                tri_ka=self.tri_ka,
                tri_kd=self.tri_kd,
                edge_ke=self.bending_ke,
                edge_kd=self.bending_kd,
                particle_radius=self.cloth_particle_radius,
            )

            self.builder.color()

        self.model = self.builder.finalize(requires_grad=False)

        self.model.soft_contact_ke = self.soft_contact_ke
        self.model.soft_contact_kd = self.soft_contact_kd
        self.model.soft_contact_mu = self.self_contact_friction

        self.actions_executed = []

        if num_frames is None:
            if self.add_robot:
                episode_duration = np.sum(self.robot1_transition_duration)
            else:
                episode_duration = 10.0

            self.num_frames = int(episode_duration / self.frame_dt)
        else:
            self.num_frames = num_frames

        self.sim_dt = self.frame_dt / max(1, self.num_substeps)
        self.sim_steps = self.num_frames * self.num_substeps
        self.sim_step = 0
        self.sim_time = 0.0

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.robot_target_joint_qd = wp.empty_like(self.state_0.joint_qd)

        self.control = self.model.control()
        self.contacts = self.model.collide(self.state_0)

        self.sim_time = 0.0

         #we are hard coding keypoints here

        self.keypoint_positions = {
            # 'top_left': (37, 1.0, 40),
            # # 'top_left': (26, 10, 54),
            # 'top_right': (-37, 1.0, 40),
            # # 'top_right': (-26, 10, 55),
            # 'left_shoulder': (14, 1.0, 69),
            # 'right_shoulder': (-14, 1.0, 69),
            # 'bottom_left': (13, 1.0, 30),
            # 'bottom_right': (-13, 1.0, 30),
        }

        self.keypoint_vertices = []
        self.closest_mesh_positions = []

        # initialize robot solver
        self.robot_solver = SolverFeatherstone(self.model, update_mass_matrix_interval=self.num_substeps)
        self.set_up_control()

        self.cloth_solver: SolverVBD | None = None
        if self.add_cloth:
            # initialize cloth solver
            #   set edge rest angle to zero to disable bending, this is currently a walkaround to make VBDSolver stable
            #   TODO: fix VBDSolver's bending issue
            self.model.edge_rest_angle.zero_()
            self.cloth_solver = SolverVBD(
                self.model,
                iterations=self.iterations,
                self_contact_radius=self.self_contact_radius,
                self_contact_margin=self.self_contact_margin,
                handle_self_contact=True,
                vertex_collision_buffer_pre_alloc=32,
                edge_collision_buffer_pre_alloc=64,
                integrate_with_external_rigid_solver=True,
                collision_detection_interval=-1,
            )


        if self.stage_path is not None:
            self.renderer = newton.viewer.RendererUsd(
                stage=self.stage_path,
                model=self.model,
                scaling=0.05, #0.05 originally
                show_joints=False,
                show_particles=True,
                # near_plane=0.01,
                # far_plane=100.0,
                # enable_backface_culling=False,
            )
        else:
            self.renderer = None
    

        # graph capture
        if self.add_cloth:
            self.capture_cuda_graph()
    
    def find_closest_mesh_vertices(self):
        for k,pos in self.keypoint_positions.items():
            pos = wp.vec3(*pos)
            
            closest_vertex = None
            closest_distance = float('inf')

            particles = self.state_0.particle_q.numpy()

            for i, vertex in enumerate(particles):
                distance = wp.length(vertex - pos)
                if distance < closest_distance:
                    closest_distance = distance
                    closest_vertex = i
            
            self.keypoint_vertices.append(closest_vertex)
            self.closest_mesh_positions.append(particles[closest_vertex])

            print(
                f"Closest vertex to \033[94m{k}\033[0m at position \033[94m{pos}\033[0m "
                f"is vertex {closest_vertex} at pos \033[94m{particles[closest_vertex]}\033[0m "
                f"with distance {closest_distance:.4f}")

    def center_cloth(self, mesh_points):
        mesh_points_np = np.array(mesh_points)

        max_x = mesh_points_np[:, 0].max()
        min_x = mesh_points_np[:, 0].min()

        #keep width less than 80 cm, for now...
        self.scaled_width = min(80 / (max_x - min_x), 1.0)
        # self.cloth_particle_radius *= 1/self.scaled_width

        print(f"scaling cloth by {self.scaled_width}")
        print(f"cloth particle radius: {self.cloth_particle_radius}")

        mesh_points_np *= self.scaled_width

        self.mean_x = mesh_points_np[:, 0].mean().copy()
        # you need this because not even distribution
        self.mean_y = mesh_points_np[:, 1].mean().copy()
        self.mean_z = mesh_points_np[:, 2].mean().copy()

        self.min_y = mesh_points_np[:, 1].min().copy()
        self.max_y = mesh_points_np[:, 1].max().copy()

        self.max_z = mesh_points_np[:, 2].max().copy()
        self.min_z = mesh_points_np[:, 2].min().copy()

        self.max_x = mesh_points_np[:, 0].max().copy()
        self.min_x = mesh_points_np[:, 0].min().copy()

        print(f"Cloth X range: {self.min_x} to {self.max_x}")
        print(f"Cloth Y range: {self.min_y} to {self.max_y}")
        print(f"Cloth Z range: {self.min_z} to {self.max_z}")

    def v_id_map(self,vertices):
        v_map = [None] * len(vertices)
        v_map[0] = 0
        for i in range(1, len(vertices)):
            if all(vertices[i - 1] == vertices[i]):   # duplicate vertex
                v_map[i] = v_map[i-1]
            else:
                v_map[i] = v_map[i-1] + 1           # new vertex
        return v_map
    
    def load_keypoints_from_segmentation(self, meshpoints, indices):
        index_mapping = {} #maps from vertex index to label
        label_mapping = {} #maps from label to list of vertex indices

        #parse the segmentation txt file
        with open(os.path.join(self.cloth_path, f"{self.cloth_name}_sim_segmentation.txt")) as f:
            for lineno, line in enumerate(f, start=1):  # line numbers start at 1, lineno -1 = vertex index
                labels = line.strip().split(",")
                for label in labels:
                    index_mapping[lineno-1] = label
                    if label in label_mapping:
                        label_mapping[label].append(lineno-1)
                    else:
                        label_mapping[label] = [lineno]

        #position invariant label mapping
        self.pinv_label_mapping = {}

        
        for label, indices in label_mapping.items():
            #we need to find the particle index matching the segmentation point in the cloth
            # remapped_indices = [i for i, actual in enumerate(self.v_map) if actual in indices]

            #ok if we did the mesh_points duplicate removal before, then we can just use the indices directly
            label_positions = [meshpoints[i] for i in indices]
            label_positions = np.array(label_positions)
            
            self.pinv_label_mapping[label] = []

            # if "stitch" in label:
            #     self.renderer.render_points(
            #         points=[wp.vec3(v) for v in label_positions],
            #         name=label,
            #         colors=(1, 0, 0),
            #         radius=0.7,
            #         as_spheres=True
            #     )

            if "sleeve" in label and ("right" in label or "left" in label):
                # self.renderer.render_points(
                #     points=[wp.vec3(v) for v in label_positions],
                #     name=label,
                #     colors=(0, 1, 1),
                #     radius=0.7,
                #     as_spheres=True
                # )

                # 1. Center points
                X_centered = label_positions - label_positions.mean(axis=0)

                # 2. Compute PCA
                pca = PCA(n_components=3)
                pca.fit(X_centered)
                sleeve_axis = pca.components_[0]  # first principal component = sleeve axis

                # 3. Project points along the axis
                projections = X_centered.dot(sleeve_axis)  # scalar positions along axis

                # 4. Find endpoints along the sleeve
                num_endpoints = max(40, int(len(label_positions) * 0.03))
                end_indices = np.argsort(projections)[:num_endpoints]  # last 10 = largest
                sleeve_endpoints =  label_positions[end_indices]

                sleeve_max_y_idx = np.argmax(sleeve_endpoints[:, 1])
                sleeve_max_y_point = sleeve_endpoints[sleeve_max_y_idx]

                # end_sleeves = [label_positions[i] for i in projections]

                tree = KDTree(meshpoints)
                dist, max_y_idx = tree.query(sleeve_max_y_point)

                if "right" in label:
                    self.right_sleeve_end_idx = max_y_idx
                elif "left" in label:
                    self.left_sleeve_end_idx = max_y_idx

                # self.renderer.render_points(
                #     points=[wp.vec3(v) for v in sleeves],
                #     name="end_sleeves_" + label,
                #     colors=(0, 1, 0),
                #     radius=0.7,
                #     as_spheres=True
                # )




        
        print("done with loading segmentation")


    def render_stitches(self):
        for label, v_indices in self.pinv_label_mapping.items():
            self.render_points(
                points=[self.state_0.particle_q.numpy()[i] for i in v_indices],
                name=label,
                colors=(1, 0, 0),
                radius=0.7,
                as_spheres=True
            )

    def find_keypoints(self):
        """
        heuristic:
        left/right shoulder: (x_waist, ~max_z)
        bottom left/right: (x_waist, ~min_z)
        top left/right: (x', ~max_z)
        """

        clothname = self.cloth_name

        try: 
            with open(newton.examples.get_asset(os.path.join("/scratch/joshuaya/GarmentCodeData/garments_5000_1", "default_body", clothname, f"{clothname}_design_params.yaml"))) as f:
                design = yaml.safe_load(f)["design"]
                # print(design)
        except Exception as e:
            print(f"Error loading design parameters: {e}")

        try:
            with open(newton.examples.get_asset(os.path.join("/scratch/joshuaya/GarmentCodeData/garments_5000_1", "default_body", clothname, f"{clothname}_body_measurements.yaml"))) as f:
                body = yaml.safe_load(f)["body"]
        except Exception as e:
            print(f"Error loading body measurements: {e}")

        shoulder_width = body["shoulder_w"] * self.scaled_width

        # Index into sleeve parameters
        sleeve_length = design["sleeve"]["length"]["v"] * body["arm_length"] * 0.7 * self.scaled_width
        print(sleeve_length)
        sleeve_angle = design["sleeve"]["sleeve_angle"]["v"] #degrees
        print(sleeve_angle)

        # Waist parameters
        waist_width = design["waistband"]["waist"]["v"] * body["waist_line"] * 0.9 * self.scaled_width

        shirt_length = design["shirt"]["length"]["v"] * body["waist_line"] * 0.9 * self.scaled_width
        shirt_length = body["waist_over_bust_line"] * self.scaled_width

        # shirt_length = body["vert_bust_line"] + (body["waist_line"] - body["bust_line"])

        print(self.cloth_name)

        print(f"Sleeve length: {sleeve_length}, sleeve_angle: {sleeve_angle}, waist_width: {waist_width}, shirt_length: {shirt_length}")

        particles = self.state_0.particle_q.numpy()

        max_z = float('-inf')
        min_z = float('inf')

        max_x = float('-inf')
        min_x = float('inf')

        for i, vertex in enumerate(particles):
            max_z = max(max_z, vertex[2])
            min_z = min(min_z, vertex[2])
            max_x = max(max_x, vertex[0])
            min_x = min(min_x, vertex[0])

        print(f"Max Z: {max_z}, Min Z: {min_z}, Max X: {max_x}, Min X: {min_x}")

        # particles = self.state_0.particle_q.numpy()

        # closest_distance = float('inf')

        # for i, vertex in enumerate(particles):
        #     distance = wp.length(vertex[2] - min_z)
        #     if abs(distance) < closest_distance:
        #         closest_distance = abs(distance)
        #         closest_vertex = i

        self.keypoint_positions["left_shoulder"] = (shoulder_width/2, 0.0, max_z -4)
        self.keypoint_positions["right_shoulder"] = (-shoulder_width/2, 0.0, max_z -4)

        self.keypoint_positions["left_shoulder"] = (shoulder_width/2, 0.0, max_z -4)
        self.keypoint_positions["left_shoulder"] = (shoulder_width/2, 0.0, max_z -4)

        self.keypoint_positions["bottom_left"] = (waist_width/2, 0.0, max_z - shirt_length)
        self.keypoint_positions["bottom_right"] = (-waist_width/2, 0.0, max_z - shirt_length)

        # self.keypoint_positions["top_left"] = ((waist_width/2 + np.cos(np.radians(sleeve_angle)) * sleeve_length), 0.0 , max_z - np.cos(np.sin(sleeve_angle)) * sleeve_length)
        # self.keypoint_positions["top_right"] = (-(waist_width/2 + np.cos(np.radians(sleeve_angle)) * sleeve_length), 0.0 , max_z - np.cos(np.sin(sleeve_angle)) * sleeve_length)

        self.keypoint_positions["top_left"] = particles[self.left_sleeve_end_idx]
        self.keypoint_positions["top_right"] = particles[self.right_sleeve_end_idx]

    def get_current_keypoint_positions(self):
        keypoint_names = list(self.keypoint_positions.keys())
        
        current_keypoint_positions = {}
        for index, vertex in enumerate(self.keypoint_vertices):
            current_particles = self.state_0.particle_q.numpy()

            pos = current_particles[vertex]
            current_keypoint_positions[keypoint_names[index]] = torch.tensor(pos, dtype=torch.float32)
        return current_keypoint_positions

    def render_keypoints(self):
        positions = []
        for index in self.keypoint_vertices:
            current_particles = self.state_0.particle_q.numpy()

            pos = current_particles[index]

            positions.append(wp.vec3(*pos))
            # self.renderer.render_sphere(name=f"sphere {index}", pos=pos, rot=wp.quat_identity(), radius=1.5, color=(0, 0, 1))
        
        guessed = []
        for k,pos in self.keypoint_positions.items():
            guessed.append(wp.vec3(*pos))
        
        self.renderer.render_points(
            points= guessed,
            name=f"guessed_data_keypoints",
            colors=(1, 0, 0),
            radius=1.5,
            as_spheres=True
        )
        
        self.renderer.render_points(
            points= positions,
            name=f"closest_data_keypoints",
            colors=(0, 0, 1),
            radius=1.0,
            as_spheres=True
        )


    def set_up_control(self): #this function essentially sets up control for the endeffector position and orientation 
        wp.set_module_options({"enable_backward": True})
        
        self.control = self.model.control()

        # we are controlling the velocity
        out_dim = 6 # [x,y,z ,qx, qy, qz]
        in_dim = 9 #self.model.joint_dof_count

        def onehot(i, out_dim): #one component is 1, rest are 0
            x = wp.array([1.0 if j == i else 0.0 for j in range(out_dim)], dtype=float)
            return x

        self.robot1_Jacobian_one_hots = [onehot(i, out_dim) for i in range(out_dim)] #matrix is out_dim x in_dim
        self.robot2_Jacobian_one_hots = [onehot(i, out_dim) for i in range(out_dim)] #matrix is out_dim x in_dim

        @wp.kernel 
        def compute_body_out(body_qd: wp.array(dtype=wp.spatial_vector), ee_id: int , ee_offset: wp.transform, body_out: wp.array(dtype=float)):
            # TODO verify transform twist
            mv = transform_twist(ee_offset, body_qd[(ee_id)])
            for i in range(6):
                body_out[i] = mv[i]

        self.compute_body_out_kernel = compute_body_out
        self.temp_state_for_jacobian = self.model.state(requires_grad=True)

        self.robot1_body_out = wp.empty(out_dim, dtype=float, requires_grad=True) #output buffer for compute_body_out_kernel
        self.robot2_body_out = wp.empty(out_dim, dtype=float, requires_grad=True)

        self.robot1_J_flat = wp.empty(out_dim * in_dim, dtype=float)
        self.robot2_J_flat = wp.empty(out_dim * in_dim, dtype=float) 

        self.ee_delta_right = wp.empty(1, dtype=wp.spatial_vector) #desired end effector delta
        self.ee_delta_left = wp.empty(1, dtype=wp.spatial_vector) #desired end effector delta
        
        self.initial_pose_right = self.model.joint_q.numpy()[0:9]
        self.initial_pose_left = self.model.joint_q.numpy()[9:18]

    def capture_cuda_graph(self):
        if self.use_cuda_graph:
            with wp.ScopedCapture() as capture:
                self.integrate_frame()

            self.cuda_graph = capture.graph

    def create_articulation(self, builder):
        asset_path = newton.utils.download_asset("franka_emika_panda")

        shape_cfg = ModelBuilder.ShapeConfig()
        shape_cfg.mu = self.robot_friction

        builder.default_shape_cfg = ModelBuilder.ShapeConfig()

        #Robot 1 (Right robot) - joints 0-8
        newton.utils.parse_urdf(
            str(asset_path / "urdf" / "fr3_franka_hand.urdf"),
            builder,
            up_axis=self.up_axis,
            xform=wp.transform(
                (-(self.table_length/2 + 15), -20, -5),
                # (-0.5, -0.2, 0.5),
                wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -math.pi * 0.5),
            ),
            floating=False,
            scale=100,  # unit: cm
            enable_self_collisions=False,
            collapse_fixed_joints=True,
            force_show_colliders=False,
        )
        # builder.joint_q[0:6] = [0.0, 0.0, 0.0, -1.59695, 0.0, 2.5307] 
        #there is actually 9 joints, not sure why we only control 6..

        self.robot1_joint_start = 0
        self.robot1_joint_count = builder.joint_dof_count  # Should be 9
        self.robot1_body_start = 0
        self.robot1_body_count = builder.body_count        # Should be 9
        self.endeffector_right_id = builder.body_count - 3  # Should be 6 

        print(f"Robot 1: joints {self.robot1_joint_start}-{self.robot1_joint_start + self.robot1_joint_count - 1}")
        print(f"Robot 1: bodies {self.robot1_body_start}-{self.robot1_body_start + self.robot1_body_count - 1}")
        print(f"Robot 1 end-effector ID: {self.endeffector_right_id}")

        # Robot 2 (Left robot) - joints 9-17
        newton.utils.parse_urdf(
            str(asset_path / "urdf" / "fr3_franka_hand.urdf"),
            builder,
            up_axis=self.up_axis,
            xform=wp.transform(
                ((self.table_length/2 + 15), -20, -5), #remember that the base of the robot has some length
                # (-0.5, -0.2, 0.5),
                # wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -math.pi * 0.5),
                wp.quat_rpy(math.pi * 0.5, 0.0, math.pi), #z x y
            ),
            floating=False,
            scale=100,  # unit: cm
            enable_self_collisions=False,
            collapse_fixed_joints=True,
            force_show_colliders=False,
        )
        # builder.joint_q[9:15] = [0.0, 0.0, 0.0, -1.5695, 0.0, 2.5307] # yellow joint | green joint are the ones being controlled

        # builder.joint_q = [
        #     -0.18053661,
        #  -0.7374746,
        #     0.05536749, 
        #   -2.5866921,   
        #   0.03760305, 
        #   2.5249953, 
        #   0.17684303,  
        #   2.0707765,
        #    2.073893,

        #    0.153661,
        #  -0.7374746,  
        #   0.05536749, 
        #   -2.5866921,   
        #   0.03760305, 
        #   2.5249953, 
        #   3.31684303,  
        #   2.0707765,
        #    2.073893, 
        # ]

        builder.joint_q = [-0.44690463, -0.16360998, 0.0331634, -1.9243704, 0.00629504, 1.7765778, 0.35964075, 0.12428027, 0.13249618, 0.45105037, -0.12774606, -0.0442286, -1.8778946, -0.0152316, 1.7634982, 4.319466, 0.12590145, 0.130876181]

        self.robot2_joint_start = self.robot1_joint_count  # Should be 9
        self.robot2_joint_count = builder.joint_dof_count - self.robot1_body_count  # Should be 9
        self.robot2_body_start = self.robot1_body_count   # Should be 9
        self.robot2_body_count = builder.body_count - self.robot1_body_count        # Should be 9
        self.endeffector_left_id = builder.body_count - 3  # Should be 15 (9 + 6)

        print(f"Robot 2: joints {self.robot2_joint_start}-{self.robot2_joint_start + self.robot2_joint_count - 1}")
        print(f"Robot 2: bodies {self.robot2_body_start}-{self.robot2_body_start + self.robot2_body_count - 1}")
        print(f"Robot 2 end-effector ID: {self.endeffector_left_id}")

        # Total system verification
        print(f"Total joints: {builder.joint_dof_count} (should be 18)")
        print(f"Total bodies: {builder.body_count} (should be 18)")

        self.clamp_close_activation_val = 0.0
        self.clamp_open_activation_val = 0.8

        self.robot1_key_poses = np.empty((0, 9))
        self.robot2_key_poses = np.empty((0, 9))

        self.robot1_key_poses_time = np.cumsum(self.robot1_key_poses[:,0])
        self.robot2_key_poses_time = np.cumsum(self.robot1_key_poses[:,0])

        self.endeffector_offset = wp.transform([0.0, 0.0, 22], wp.quat_identity()) #transformation from end effector to the gripper I believe



    def compute_body_jacobian(
        self,
        model: Model,
        robot_id: int,
        joint_q: wp.array,
        joint_qd: wp.array,
        include_rotation: bool = False,
    ):
        """
        Compute the Jacobian of the end effector's velocity related to joint_q
        """

        joint_q.requires_grad = True
        joint_qd.requires_grad = True

        # print(f"model.joint_dof_count{model.joint_dof_count}") # 18 with 2
        in_dim = 9
        # in_dim = 9
        out_dim = 6 if include_rotation else 3

        tape = wp.Tape()
        with tape:
            eval_fk(model, joint_q, joint_qd, self.temp_state_for_jacobian) # warp kernel to eval forward kinematics to update body_q and body_qd based on the joint_q and joint_qd but updates updates the state's body information for self.temp_state_for_jacobian

            if (robot_id == 1):
                #extract robot 1 end effector twist
                wp.launch(
                    self.compute_body_out_kernel, 1, inputs=[self.temp_state_for_jacobian.body_qd, self.endeffector_right_id, self.endeffector_offset], outputs=[self.robot1_body_out], #transform state body_qd using end effector offset
                )
            else:
                #extract robot 2 end effector twist
                wp.launch(
                    self.compute_body_out_kernel, 1, inputs=[self.temp_state_for_jacobian.body_qd, self.endeffector_left_id, self.endeffector_offset], outputs=[self.robot2_body_out], #transform state body_qd using end effector offset
                )

        for i in range(out_dim):
            if (robot_id == 1):
                tape.backward(grads={self.robot1_body_out: self.robot1_Jacobian_one_hots[i]})
                robot1_grad = joint_qd.grad.numpy()[0:9]
                wp.copy(self.robot1_J_flat[i * in_dim : (i + 1) * in_dim], wp.array(robot1_grad, dtype=float))
            else:
                tape.backward(grads={self.robot2_body_out: self.robot2_Jacobian_one_hots[i]})
                robot2_grad = joint_qd.grad.numpy()[9:18]
                wp.copy(self.robot2_J_flat[i * in_dim : (i + 1) * in_dim], wp.array(robot2_grad, dtype=float)) 

            tape.zero()
    
    
    def generate_action_sequence(self):
        current_cloth_keypoints = self.get_current_keypoint_positions()
        # for key,item in current_cloth_keypoints.items():
        #     current_cloth_keypoints[key][1] -= 0.5 #move down slightly
        #     if ("shoulder" in key):
        #        current_cloth_keypoints[key][1] -= 0.9 #move even more 

        action_mappings = self.state_machine(current_cloth_keypoints) #can be multiple 

        print(f"length of updated key robot poses {len(self.robot1_key_poses)}")
        # print(action_mappings)

        for action_string in action_mappings.keys():
            print(f"Would Execute Action: {action_string}")

        for action_string in action_mappings.keys():
            if action_string in self.actions_executed:
                return None #do not do it if string is there already
            
        print("action is not in list")
        
        for action_string in action_mappings.keys():
            self.actions_executed.append(action_string)
                
        # for action_string in action_mappings.keys():
            # print(f"\033[91m Executing Action: {action_string}  \033[0m")

        for action_string, action in action_mappings.items():
            #determine whether this is for left or right side

            for acts_primitives, stage_steps in action:
                acts_primitives = torch.stack(acts_primitives) # to support 

                stage_times = [math.ceil(3.0 * step * self.frame_dt) for step in stage_steps]
                waypoint_pos = acts_primitives[:,:3]

                print(acts_primitives[0])
                gripper_transform = [combined_rotation(rot.item()) for rot in acts_primitives[:, 3:4]]
                # print(gripper_transform[0])

                gripper_pos = [self.clamp_close_activation_val if binary > 0 else self.clamp_open_activation_val for binary in acts_primitives[:, 4:]]

                # ok, so no need for any tensor stuff
                action_primitive_robot_poses = [] 
                for i in range(len(acts_primitives)):
                    # translation_duration, gripper transform (3D position, 4D quaternion), gripper open or closed val
                    action_primitive_robot_poses.append([stage_times[i], *waypoint_pos[i], *gripper_transform[i], gripper_pos[i]])

                #execute actions based on right or left side 
                if "right" in action_string.casefold():
                    # print(f"action_primitive_robot_poses: {action_primitive_robot_poses}")
                    self.robot1_key_poses = np.concatenate([self.robot1_key_poses, action_primitive_robot_poses], axis=0)

                    # print(f"updated robot key poses: {self.robot1_key_poses}")
                    self.robot1_key_poses_time = np.cumsum(self.robot1_key_poses[:, 0])
                    self.robot1_transition_duration = self.robot1_key_poses[:, 0] 
                    self.robot1_targets = self.robot1_key_poses[:, 1:]
                else:
                    self.robot2_key_poses = np.concatenate([self.robot2_key_poses, action_primitive_robot_poses], axis=0)

                    self.robot2_key_poses_time = np.cumsum(self.robot2_key_poses[:, 0])
                    self.robot2_transition_duration = self.robot2_key_poses[:, 0] 
                    self.robot2_targets = self.robot2_key_poses[:, 1:]

    def generate_action_target(self):
        robot1_last_time = self.robot1_key_poses_time[-1] if len(self.robot1_key_poses_time) > 0 else None
        robot2_last_time = self.robot2_key_poses_time[-1] if len(self.robot2_key_poses_time) > 0 else None

        current_cloth_keypoints = self.get_current_keypoint_positions()
        # for key,item in current_cloth_keypoints.items():
        #     current_cloth_keypoints[key][1] -= 0.9 #move down slightly
        #     if ("shoulder" in key):
        #        current_cloth_keypoints[key][1] -= 0.3 #move even more 
        
        self.check_folded_arms(current_cloth_keypoints)

        if robot1_last_time is None:
            print("Right Robot: No more Actions to Execute! Generate More ")
            # zero_velocities = np.zeros(self.model.joint_dof_count, dtype=np.float32)
            # self.robot_target_joint_qd.assign(zero_velocities)
            self.generate_action_sequence() 
            self.is_right_arm_folded = True
        
        robot1_current_interval = np.searchsorted(self.robot1_key_poses_time, self.sim_time)
        if robot1_current_interval >= len(self.robot1_targets):
            self.generate_action_sequence()
            return

        self.robot1_target = self.robot1_targets[robot1_current_interval]
        # print("Right Robot Moving")

        if robot2_last_time is None:
            print("Left Robot: No more Actions to Execute! Generate More ")
            self.generate_action_sequence()
            self.is_left_arm_folded = True

        robot2_current_interval = np.searchsorted(self.robot2_key_poses_time, self.sim_time)
        if robot2_current_interval >= len(self.robot2_targets):
            self.generate_action_sequence()
            return

        self.robot2_target = self.robot2_targets[robot2_current_interval]
        # print("left Robot Moving")


    def generate_control_joint_qd(
        self,
        state_in: State,
    ):
        """Gererate control joint velocities for both robots simultaneously based on the current state and target pose. """

        # self.generate_action_sequence())
        self.generate_action_target()

        #delta pose for robot 1 based on our target and end effector transform
        wp.launch(
            compute_ee_delta,
            dim=1,
            inputs=[
                state_in.body_q,
                self.endeffector_offset,
                self.endeffector_right_id,
                self.bodies_per_env,
                wp.transform(*self.robot1_target[:7]), #our target is cast to wp.transform
            ],
            outputs=[self.ee_delta_right],
            # device = self.device
        )

        #delta pose for robot 2 based on our target and end effector transform
        wp.launch(
            compute_ee_delta,
            dim=1,
            inputs=[
                state_in.body_q,
                self.endeffector_offset,
                self.endeffector_left_id,
                self.bodies_per_env,
                wp.transform(*self.robot2_target[:7]), #our target is cast to wp.transform
            ],
            outputs=[self.ee_delta_left],
            # device = self.device
        )

        #do for both robots
        self.compute_body_jacobian(
            self.model,
            1,
            state_in.joint_q,
            state_in.joint_qd,
            include_rotation=True,
        )

        self.compute_body_jacobian(
            self.model,
            2,
            state_in.joint_q,
            state_in.joint_qd,
            include_rotation=True,
        )

        # Create full joint velocity array (18 DOF)
        full_delta_q = np.zeros(self.model.joint_dof_count, dtype=np.float32)
        
        # do this for right robot
        robot1_J = self.robot1_J_flat.numpy().reshape(-1, 9)

        robot1_delta_target = self.ee_delta_right.numpy()[0]
        robot1_J_inv = np.linalg.pinv(robot1_J)

        # 2. Compute null-space projector - I is size [num_joints x num_joints]
        I = np.eye(robot1_J.shape[1], dtype=np.float32)
        N = I - robot1_J_inv @ robot1_J

        q_robot1 = state_in.joint_q[0:9].numpy()

        # 3. Define a desired "elbow-up" reference posture
        q_des_robot1 = q_robot1.copy()
        q_des_robot1[1:] = self.initial_pose_right[1:]  # e.g., set elbow joint around 1 rad to keep it up

        # 4. Define a null-space velocity term pulling joints toward q_des - K_null is a small gain so it doesn't override main task
        K_null = 1.0
        delta_q_null = K_null * (q_des_robot1 - q_robot1)

        # 5. Combine primary task and null-space controller
        delta_q_robot1 = robot1_J_inv @ robot1_delta_target + N @ delta_q_null

        # Apply gripper finger control
        delta_q_robot1[7] = self.robot1_target[-1] * 3.5 - q_robot1[7]
        delta_q_robot1[8] = self.robot1_target[-1] * 3.5 - q_robot1[8]

        full_delta_q[0:9] = delta_q_robot1

        #####
        # #### 
        ###

         # do this for left robot
        robot2_J = self.robot2_J_flat.numpy().reshape(-1, 9)

        robot2_delta_target = self.ee_delta_left.numpy()[0]
        robot2_J_inv = np.linalg.pinv(robot2_J)

        # 2. Compute null-space projector - I is size [num_joints x num_joints]
        I = np.eye(robot2_J.shape[1], dtype=np.float32)
        N = I - robot2_J_inv @ robot2_J

        q_robot2 = state_in.joint_q.numpy()[9:18]

        # 3. Define a desired "elbow-up" reference posture
        q_des_robot2 = q_robot2.copy()
        q_des_robot2[1:] = self.initial_pose_left[1:]  # e.g., set elbow joint around 1 rad to keep it up

        # 4. Define a null-space velocity term pulling joints toward q_des - K_null is a small gain so it doesn't override main task
        K_null = 1.0
        delta_q_null = K_null * (q_des_robot2 - q_robot2)

        # 5. Combine primary task and null-space controller
        delta_q_robot2 = robot2_J_inv @ robot2_delta_target + N @ delta_q_null

        # Apply gripper finger control
        delta_q_robot2[7] = self.robot2_target[-1] * 3.5 - q_robot2[7]
        delta_q_robot2[8] = self.robot2_target[-1] * 3.5 - q_robot2[8]

        full_delta_q[9:18] = delta_q_robot2
        
        self.robot_target_joint_qd.assign(0.6 * full_delta_q)


    def step(self): 
        # okay so we need to wait for the cloth to fall down, before we use the state machine
        if (self.cur_frame > 49):
            self.generate_control_joint_qd(self.state_0) #originally we input a sequence of waypoints, but now we need to generate control dynamically
            # print(f"cur_frame: {self.builder.joint_q}, {self.state_0.joint_q}")        

        if self.use_cuda_graph:
            wp.capture_launch(self.cuda_graph)
            self.sim_time += self.sim_dt * self.num_substeps
        else:
            self.integrate_frame()
        
        self.cur_frame += 1

    def integrate_frame(self):
        for _step in range(self.num_substeps):
            # robot sim
            self.state_0.clear_forces()
            self.state_1.clear_forces()

            if self.add_robot:
                particle_count = self.model.particle_count
                # set particle_count = 0 to circumvent
                self.model.particle_count = 0
                self.model.gravity = wp.vec3(0)

                # Update the robot pose - this will modify state_0 and copy to state_1
                self.model.shape_contact_pair_count = 0

                self.state_0.joint_qd.assign(self.robot_target_joint_qd)
                # Just update the forward kinematics to get body positions from joint coordinates
                self.robot_solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)

                self.state_0.particle_f.zero_()

                self.model.particle_count = particle_count
                self.model.gravity = wp.vec3(0, self.gravity, 0)

            # cloth sim
            self.contacts = self.model.collide(self.state_0, soft_contact_margin=self.cloth_body_contact_margin)

            if self.add_cloth:
                self.cloth_solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)

            self.state_0, self.state_1 = self.state_1, self.state_0

            self.sim_time += self.sim_dt

    def render(self, frame_idx):
        if self.renderer is None:
            return

        with wp.ScopedTimer("render", active=False):
            self.renderer.begin_frame(self.sim_time)
            self.renderer.render(self.state_0)
            # self._render_key_poses()

            if len(self.keypoint_vertices) >0:
                self.render_keypoints()
            
            # if len(self.pinv_label_mapping) >0:
                # self.render_stitches()
            
            self.renderer.end_frame()

            # if self.renderer:
            #     print(f"Saving USD stage... {frame_idx}")
            #     self.renderer.save()
    

    
    def check_folded_arms(self, keypoint_positions):
        top_midpoint = (keypoint_positions['top_right'] + keypoint_positions['top_left'])/2
        bottom_midpoint = (keypoint_positions['bottom_right'] + keypoint_positions['bottom_left'])/2

        alpha = 0.8
        bottom_right_quarter_point = alpha * bottom_midpoint + (1-alpha) * keypoint_positions['bottom_right']
        bottom_left_quarter_point = alpha * bottom_midpoint + (1-alpha) * keypoint_positions['bottom_left']

        right_midpoint = (keypoint_positions['right_shoulder'] + keypoint_positions['bottom_right'])/2 
        left_midpoint = (keypoint_positions['left_shoulder'] + keypoint_positions['bottom_left'])/2 

        arm_length = np.linalg.norm(keypoint_positions['right_shoulder'] - keypoint_positions['top_right']) * 1.3

        right_shoulder_to_arm_fold = (bottom_right_quarter_point - keypoint_positions['right_shoulder'])
        right_arm_place_point = keypoint_positions['right_shoulder'] + (right_shoulder_to_arm_fold/np.linalg.norm(right_shoulder_to_arm_fold))*arm_length

        left_shoulder_to_arm_fold = (bottom_left_quarter_point - keypoint_positions['left_shoulder'])
        left_arm_place_point = keypoint_positions['left_shoulder'] + (left_shoulder_to_arm_fold/np.linalg.norm(left_shoulder_to_arm_fold))*arm_length

        right_should_arm_double_fold = keypoint_positions['bottom_right'] + (keypoint_positions['right_shoulder'] - right_arm_place_point) * 0.8
        left_should_arm_double_fold = keypoint_positions['bottom_left'] + (keypoint_positions['left_shoulder'] - left_arm_place_point) * 0.8

        # Compute distance between arm placement points

        # Minimum distance in cm
        print(f"Right Arm Place Point: {right_arm_place_point}, Left Arm Place Point: {left_arm_place_point}")
        # print(self.state_0.joint_qd)

        # the placement points cross (right is +x, left is -x)... (right is supposed to be -x, left is +x)
        #we enforce min_dist
        min_dist = 12.0
        if (right_arm_place_point[0] > left_arm_place_point[0]):
            right_arm_place_point[0] = min(right_arm_place_point[0], -min_dist/2)
            left_arm_place_point[0] = max(left_arm_place_point[0], min_dist/2)

        right_arm_place_point[2] = max(right_arm_place_point[2], float(-self.mean_z + self.min_z) + 2)
        left_arm_place_point[2] = max(left_arm_place_point[2], float(-self.mean_z + self.min_z) + 2)

        print(f"Right Arm Place Point: {right_arm_place_point}, Left Arm Place Point: {left_arm_place_point}")
        
        bottom_left_adjusted = keypoint_positions['bottom_left'].clone()
        bottom_right_adjusted = keypoint_positions['bottom_right'].clone()
        bottom_left_adjusted[0] = max(bottom_left_adjusted[0], min_dist/2)
        bottom_right_adjusted[0] = min(bottom_right_adjusted[0], -min_dist/2)

        #its not folding low enough...
        bottom_left_adjusted[2] = min(bottom_left_adjusted[2], float(-self.mean_z + self.min_z))
        bottom_right_adjusted[2] = min(bottom_right_adjusted[2], float(-self.mean_z + self.min_z))

        # bottom_left_adjusted[2] = max(bottom_left_adjusted[2], float(self.min_z + 2))
        # bottom_right_adjusted[2] = max(bottom_right_adjusted[2], float(self.min_z + 2))

        top_right_adjusted = keypoint_positions['top_right'].clone()
        top_left_adjusted = keypoint_positions['top_left'].clone()
        top_right_adjusted[1] = -0.5
        top_left_adjusted[1] = -0.5

        #well one, the 

        right_shoulder_adjusted = keypoint_positions['right_shoulder'].clone()
        right_shoulder_adjusted[0] = min(right_shoulder_adjusted[0], -min_dist/2)
        right_shoulder_adjusted[1] = -0.2

        left_shoulder_adjusted = keypoint_positions['left_shoulder'].clone()
        left_shoulder_adjusted[0] = max(left_shoulder_adjusted[0], min_dist/2)
        left_shoulder_adjusted[1] = -0.2

        self.renderer.render_sphere(name="top", pos=wp.vec3(*top_midpoint.tolist()), rot=wp.quat_identity(), radius=1.0, color=(0, 1, 0), visible=True) 
        self.renderer.render_sphere(name="bottom", pos=wp.vec3(*bottom_midpoint.tolist()), rot=wp.quat_identity(), radius=1.0, color=(0, 1, 0)) 

        self.renderer.render_line_strip(
            name="top1",
            vertices=np.array([top_midpoint, bottom_midpoint]),
            color=(1.0, 0.5, 0.0), #Orange
            radius=0.4,
            visible=True,
        )

        self.renderer.render_line_strip(
            name="top2",
            vertices=np.array([keypoint_positions['top_right'], keypoint_positions['right_shoulder']]),
            color=(0.0, 0.6, 0.6), #teal
            radius=0.4,
            visible=True,
        )

        self.renderer.render_line_strip(
            name="top3",
            vertices=np.array([keypoint_positions['top_left'], keypoint_positions['left_shoulder']]),
            color=(0.5, 0.0, 0.5), #purple
            radius=0.4,
            visible=True,
        )

        print(f"Cross Product Right Arm: X:{np.cross(top_midpoint - bottom_midpoint, keypoint_positions['top_right'] - keypoint_positions['right_shoulder'])[0]:.2f} Y: {np.cross(top_midpoint - bottom_midpoint, keypoint_positions['top_right'] - keypoint_positions['right_shoulder'])[1]:.2f} Z: {np.cross(top_midpoint - bottom_midpoint, keypoint_positions['top_right'] - keypoint_positions['right_shoulder'])[2]:.2f}")

        print(f"Cross Product Left Arm: X:{np.cross(top_midpoint - bottom_midpoint, keypoint_positions['top_left'] - keypoint_positions['left_shoulder'])[0]:2f} Y: {np.cross(top_midpoint - bottom_midpoint, keypoint_positions['top_left'] - keypoint_positions['left_shoulder'])[1]:.2f} Z: {np.cross(top_midpoint - bottom_midpoint, keypoint_positions['top_left'] - keypoint_positions['left_shoulder'])[2]:.2f}")

    
        if not self.is_right_arm_folded: 
            # self.is_right_arm_folded = np.cross(top_midpoint - bottom_midpoint, keypoint_positions['top_right'] - keypoint_positions['right_shoulder'])[1] > 0

            if (self.is_right_arm_folded):
                print(f"\033[91m Right Arm is Folded \033[0m")

        if not self.is_left_arm_folded:
            # self.is_left_arm_folded = np.cross(top_midpoint - bottom_midpoint, keypoint_positions['top_left'] - keypoint_positions['left_shoulder'])[1] < 0
            
            if (self.is_left_arm_folded):
                print(f"\033[91m Left Arm is Folded \033[0m")

        return top_midpoint, bottom_midpoint, right_arm_place_point, left_arm_place_point, right_should_arm_double_fold, left_should_arm_double_fold, bottom_right_adjusted, bottom_left_adjusted, right_shoulder_adjusted, left_shoulder_adjusted, top_right_adjusted, top_left_adjusted

        #If the right arm is really on the right

    
    def state_machine(self, keypoint_positions):
        top_midpoint, bottom_midpoint, right_arm_place_point, left_arm_place_point, right_should_arm_double_fold, left_should_arm_double_fold, bottom_right_adjusted, bottom_left_adjusted, right_shoulder_adjusted, left_shoulder_adjusted, top_right_adjusted, top_left_adjusted = self.check_folded_arms(keypoint_positions)

        action = []

        # is_right_arm_folded = True
        # is_left_arm_folded = True

        if not self.is_right_arm_folded and not self.is_left_arm_folded:
            print(f"\033[91m Executing Action: 'Fold Right Arm' from {top_right_adjusted} to {right_arm_place_point}  \033[0m")
            print(f"\033[91m Executing Action: 'Fold Left Arm' from {top_left_adjusted} to {left_arm_place_point}  \033[0m")
            return {"Fold Right Arm": [self.action_primitive_maker.pick_and_place_primitive(
                top_right_adjusted, right_arm_place_point, is_right=True, prepick_height=20.0 - 10.0
            )], 
            "Fold Left Arm": [self.action_primitive_maker.pick_and_place_primitive(
                top_left_adjusted, left_arm_place_point, is_right=False, prepick_height=20.0 - 10.0
            )
            ]}
        if not self.is_right_arm_folded:
            # return [{"pick":keypoint_positions['top_right'], "place":right_arm_place_point}]
            return {"Fold Right Arm": [self.action_primitive_maker.pick_and_place_primitive(
                top_right_adjusted, right_arm_place_point, is_right=True, prepick_height=20.0 - 10.0
            )]}
        elif not self.is_left_arm_folded:
            #  return [{"pick":keypoint_positions['top_left'], "place":left_arm_place_point}]
            return {"Fold Left Arm": [self.action_primitive_maker.pick_and_place_primitive(
                top_left_adjusted, left_arm_place_point, is_right=False, prepick_height=20.0 - 10.0
            )]}
        elif self.is_right_arm_folded and self.is_left_arm_folded:
            # return [{"pick":keypoint_positions['bottom_left'], "place":left_should_arm_double_fold},
            #           {"pick":keypoint_positions['bottom_right'], "place":right_should_arm_double_fold}]

            # return [{"place":keypoint_positions['bottom_left'], "pick":keypoint_positions['left_shoulder']},
            #       {"place":keypoint_positions['bottom_right'], "pick":keypoint_positions['right_shoulder']}]
            print(f"\033[91m Executing Action: 'Top to Bottom Right side' from {right_shoulder_adjusted} to {bottom_right_adjusted}  \033[0m")
            print(f"\033[91m Executing Action: 'Top to Bottom Left side' from {left_shoulder_adjusted} to {bottom_left_adjusted}  \033[0m")
            return {"Fold Cloth Top to Bottom: Right side": [self.action_primitive_maker.pick_and_place_primitive(
                right_shoulder_adjusted, bottom_right_adjusted, is_right=True, prepick_height=15.0 - 10.0, lift_height=28.0 - 10.0
            )], "Fold Cloth Top to Bottom: Left side": [self.action_primitive_maker.pick_and_place_primitive(
                left_shoulder_adjusted, bottom_left_adjusted, is_right=False, prepick_height=15.0 - 10.0, lift_height=28.0 - 10.0
            )]}

        print("State machine did not find any actions to generate, heuristic is not tuned ")
        return {}            # print("left and right arm are folded")
            # action = [{"place":keypoint_positions['left_shoulder'], "pick":keypoint_positions['bottom_left']}, 
            #     {"place":keypoint_positions['right_shoulder'], "pick":keypoint_positions['bottom_right']},]
    
        #rotation around the z axis
        # if len(action) == 0:
        #     return None

    def _render_key_poses(self):
        keypoints = [
            (0.31, 0.12, 0.60), #top left keypoints
            (-0.28, 0.10, 0.60), #top right keypoint
            (0.15, 0.12, 0.80), #top sleeve left 
            (-0.18, 0.10, 0.80), #top sleeve right
            (0.15, 0.12, 0.20), #bottom left
            (-0.18, 0.12, 0.20), #bottom right
        ]

        keypoints = [(x*100, y*100, z*100) for (x, y, z) in keypoints]
        all_keypoints = [(x*100, y*100, z*100) for (x, y, z) in all_keypoints]

        self.renderer.render_points(
            points=keypoints,
            name=f"data",
            colors=(1, 0, 0),
            radius=1.0,
            as_spheres=True
        )

if __name__ == "__main__":#
    
    import argparse

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", type=str, default=None, help="Override the default Warp device.")
    parser.add_argument(
        "--stage-path",
        type=lambda x: None if x == "None" else str(x),
        default="example_robot_manipulating_cloth_heuristic.usd",
        help="Path to the output USD file.",
    )
    parser.add_argument(
        "--num-frames",
        type=lambda x: None if x == "None" else int(x),
        default=None,
        help="Total number of frames. If None, the number of frames will be determined automatically.",
    )

    parser.add_argument(
        "--cloth-name",
        type=lambda x: None if x == "None" else str(x),
        default=None,
        help="Name of the cloth to manipulate.",
    )

    # self.cloth_name = "rand_0DGH540E96"
    # self.cloth_name = "rand_1NE1D935VE" #has a skirt not usable
    # self.cloth_name = "rand_05H6WP8PJX"
    # self.cloth_name = "rand_5HJO6RALMU"
    # self.cloth_name = "rand_GHGGX2L06M" #assymteirc
    # self.cloth_name = "rand_LKC1OG530J"
    # self.cloth_name = "rand_ZY50R49CHY"
    # self.cloth_name = "rand_0RB48NAGMQ"


    args = parser.parse_known_args()[0]

    print(f"Running example with device: {args.device}, stage path: {args.stage_path}, num frames: {args.num_frames}, cloth name {args.cloth_name}")

    with wp.ScopedDevice(args.device):
        example = Example(stage_path=args.stage_path, num_frames=args.num_frames, cloth_name=args.cloth_name, device=args.device)

        for frame_idx in range(example.num_frames):
            example.step()

            # print(f"joint_q at frame {frame_idx}: {example.state_0.joint_q.numpy()}")

            if (frame_idx == 49):
                example.find_keypoints()
                example.find_closest_mesh_vertices()

            if example.cloth_solver and not (frame_idx % 10):
                example.cloth_solver.rebuild_bvh(example.state_0)
                example.capture_cuda_graph()

            example.render(frame_idx)

            print(f"Frame [{frame_idx:4d}/{example.num_frames}], Time: [{frame_idx/60:.2f}]s")

        # saving at every timestep artificially increases the file size
        if example.renderer:
            print("Saving USD stage...")
            example.renderer.save()

