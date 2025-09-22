import glob
import logging
import os
import pickle

import carb
import numpy as np
import omni
from omni.physx.scripts import deformableUtils, particleUtils, physicsUtils
from pxr import Gf, PhysxSchema, Sdf, Tf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

from .. import usd_utils

log = logging.getLogger(__name__)


def list_rindex(li, x):
    for i in reversed(range(len(li))):
        if li[i] == x:
            return i
    raise ValueError(f"{x} is not in list.")


# separate stiches along the length of the sleeve
def filter_sleeve_stiches(verts, front_vert_ids, back_length_vert_ids, r=2.0):
    from scipy.spatial import KDTree

    # ignore axis along width of garment
    a = verts[back_length_vert_ids].copy()
    a[:, 2] = 0
    b = verts[front_vert_ids].copy()
    b[:, 2] = 0

    kdtree = KDTree(a)
    i = kdtree.query_ball_point(b, r)  # r in centimeters
    i = np.concatenate(i).astype(int)
    # d, i = kdtree.query(b)  # this will result in some gaps

    back_vert_ids = (i + min(back_length_vert_ids)).tolist()
    # sort to maintain original order
    back_vert_ids = list(sorted(back_vert_ids))
    length_vert_ids = list(sorted(filter(lambda x: x not in back_vert_ids, back_length_vert_ids)))

    return back_vert_ids, length_vert_ids


def _export_usd_mesh(file_path, vertices, faces):
    import kaolin
    from pxr import Gf, Usd, UsdGeom, Vt

    timecode = Usd.TimeCode.Default()
    stage = Usd.Stage.CreateInMemory()
    world = stage.DefinePrim("/World", "Xform")
    stage.SetDefaultPrim(world)
    UsdGeom.SetStageUpAxis(stage, "Y")  # TODO: kaolin default, change to "Z"

    mesh_path = "/World/geom"

    kaolin.io.usd.add_mesh(stage, mesh_path, vertices, faces, time=timecode)

    # stage.Save()
    stage.Export(file_path)
    return file_path


def get_vert_labels_metadata(vertices, faces, vert_labels):
    import igl

    border_vert_ids = np.where(igl.is_border_vertex(vertices.numpy(), faces.numpy()))[0]

    # stitches on left sleeve
    j0 = 0
    j1 = vert_labels.index("lbsleeve")
    ls_back_length_vert_ids = list(range(j0, j1))  # back stitch, and along length of arm
    i0 = list_rindex(vert_labels, "lbsleeve")
    i1 = vert_labels.index("lfsleeve")
    ls_front_vert_ids = list(range(i0 + 1, i1))  # front stitch

    ls_back_vert_ids, ls_length_vert_ids = filter_sleeve_stiches(vertices.numpy(), ls_front_vert_ids, ls_back_length_vert_ids)
    lssleeve_vert_ids = ls_back_vert_ids + ls_front_vert_ids
    for ii in lssleeve_vert_ids:
        assert vert_labels[ii] == "stitch"

    lssleeve_tri1_vert_ids = [ls_front_vert_ids[0], ls_back_vert_ids[-1], ls_length_vert_ids[-1]]
    lssleeve_tri2_vert_ids = [ls_front_vert_ids[-1], ls_back_vert_ids[0], ls_length_vert_ids[0]]

    # left sleeve opening
    l0 = j0
    l1 = list_rindex(vert_labels, "lfsleeve")
    left_opening_vert_ids = list(sorted(filter(lambda x: x >= l0 and x <= l1, border_vert_ids)))
    # order opening_vert_ids so it is a closed curve, starting from the bottom, going up from sleeve front to back
    la = 0
    lb, lc = np.where(np.diff(left_opening_vert_ids) > 1)[0] + 1
    lssleeve_opening_vert_ids = left_opening_vert_ids[la:lb] + left_opening_vert_ids[lc:] + left_opening_vert_ids[lb:lc]
    assert len(lssleeve_opening_vert_ids) == len(left_opening_vert_ids)

    # stitches on right sleeve
    j0 = list_rindex(vert_labels, "lfsleeve") + 1
    j1 = vert_labels.index("rbsleeve")
    rs_back_length_vert_ids = list(range(j0, j1))
    i0 = list_rindex(vert_labels, "rbsleeve")
    i1 = vert_labels.index("rfsleeve")
    rs_front_vert_ids = list(range(i0 + 1, i1))

    rs_back_vert_ids, rs_length_vert_ids = filter_sleeve_stiches(vertices.numpy(), rs_front_vert_ids, rs_back_length_vert_ids)
    rssleeve_vert_ids = rs_back_vert_ids + rs_front_vert_ids
    for ii in rssleeve_vert_ids:
        assert vert_labels[ii] == "stitch"

    rssleeve_tri1_vert_ids = [rs_front_vert_ids[0], rs_back_vert_ids[-1], rs_length_vert_ids[-1]]
    rssleeve_tri2_vert_ids = [rs_front_vert_ids[-1], rs_back_vert_ids[0], rs_length_vert_ids[0]]

    # right sleeve opening
    l0 = j0
    l1 = list_rindex(vert_labels, "rfsleeve")
    _rssleeve_opening_vert_ids = list(sorted(filter(lambda x: x >= l0 and x <= l1, border_vert_ids)))
    # order opening_vert_ids so it is a closed curve, starting from the bottom, going up from sleeve front to back
    # TODO: different than left sleeve opening, starts from the top instead, change so matches left?
    la = 0
    lb, lc = np.where(np.diff(_rssleeve_opening_vert_ids) > 1)[0] + 1
    rssleeve_opening_vert_ids = (
        _rssleeve_opening_vert_ids[la:lb] + _rssleeve_opening_vert_ids[lc:] + _rssleeve_opening_vert_ids[lb:lc]
    )
    assert len(rssleeve_opening_vert_ids) == len(_rssleeve_opening_vert_ids)

    metadata = dict(
        lssleeve_indices=lssleeve_vert_ids,
        rssleeve_indices=rssleeve_vert_ids,
        lssleeve_opening_indices=lssleeve_opening_vert_ids,
        rssleeve_opening_indices=rssleeve_opening_vert_ids,
        lssleeve_tri1_indices=lssleeve_tri1_vert_ids,
        lssleeve_tri2_indices=lssleeve_tri2_vert_ids,
        rssleeve_tri1_indices=rssleeve_tri1_vert_ids,
        rssleeve_tri2_indices=rssleeve_tri2_vert_ids,
    )
    return metadata


def generate_sewing_patterns_mesh(
    env_id,
    asset_name,
    dr_params,
):
    garment_type = dr_params.get("garment_type", "jacket_2200")
    N_garment_instances = int(garment_type.split("_")[-1])
    _garment_type = "_".join(garment_type.split("_")[:-1])

    garment_dir = os.path.join(os.path.dirname(__file__), "../../data/sewingpatterns/", garment_type)
    tag = dr_params.get("tag", "sim")

    garment_instance = dr_params.get("garment_instance", None)
    if garment_instance is None:
        garment_instances = list(filter(lambda x: os.path.isdir(os.path.join(garment_dir, x)), os.listdir(garment_dir)))
        assert len(garment_instances) == N_garment_instances
        # randomly choose one
        garment_instance = garment_instances[np.random.randint(0, len(garment_instances))]

    obj_file_path = os.path.join(garment_dir, garment_instance, f"{garment_instance}_{tag}.obj")
    # from https://github.com/maria-korosteleva/Garment-Pattern-Generator/blob/fad3400699feda0f99df56fdcc31a804c117eb9a/utility%20scripts/maya_segmentaion_viz.py#L33
    segmentation_path = os.path.join(garment_dir, garment_instance, f"{garment_instance}_{tag}_segmentation.txt")

    import kaolin

    vertices, faces, _, _, _, _, _, _ = kaolin.io.obj.import_mesh(obj_file_path)

    # load labels
    with open(segmentation_path, "r") as f:
        vert_labels = [line.rstrip() for line in f]  # remove \n
    # unique_labels = list(set(vert_labels))  # all unique labels available

    asset_file_path = os.path.join(os.path.dirname(__file__), f"../../assets/{asset_name}_{env_id}.usd")
    if os.path.exists(asset_file_path):
        os.remove(asset_file_path)
    _export_usd_mesh(asset_file_path, vertices, faces)

    metadata = get_vert_labels_metadata(vertices, faces, vert_labels)
    metadata.update(
        garment_instance=garment_instance,
    )

    metadata_file_path = os.path.join(os.path.dirname(__file__), f"../../assets/{asset_name}_{env_id}.pkl")
    if os.path.exists(metadata_file_path):
        os.remove(metadata_file_path)
    pickle.dump(metadata, open(metadata_file_path, "wb"))

    return asset_file_path


def add_sewing_patterns_mesh(
    stage,
    env_id,
    env_xform,
    garment_mesh_path,
    dr_params,
    return_metadata: bool = False,
):
    stage_units = UsdGeom.GetStageMetersPerUnit(stage)
    SewingPatterns_dr_params = dr_params.get("__SewingPatterns", {})
    Xformable_dr_params = dr_params.get("Xformable", {})

    asset_file_path = generate_sewing_patterns_mesh(env_id, garment_mesh_path.name, SewingPatterns_dr_params)
    metadata = pickle.load(open(asset_file_path[:-3] + "pkl", "rb"))

    # --- reference sewing patterns mesh ---

    ref = Sdf.Reference(asset_file_path, Sdf.Path("/World/geom"))

    stage.DefinePrim(garment_mesh_path).GetReferences().AddReference(ref)
    garment_mesh = UsdGeom.Mesh.Get(stage, garment_mesh_path)
    assert garment_mesh

    garment_mesh.ClearXformOpOrder()
    physicsUtils.setup_transform_as_scale_orient_translate(garment_mesh)

    # --- change default local frame for garment mesh
    # so aligned with standing up T-pose of human mesh

    translate = Xformable_dr_params.get("Translate", [0.0, 0.0, 1.5])
    translate = Gf.Vec3f(*translate)
    translate /= stage_units

    _rot = usd_utils.euler_to_axis_angle([90.0, 0.0, 180.0])  # standing upright
    _quat = Gf.Quatf(_rot.GetQuat())

    # axis angle, in degrees
    # will be converted to quaternion
    rot = Xformable_dr_params.get("_Rotate", [0.0, 0.0, 0.0, 0.0])
    rot = Gf.Rotation(rot[:3], rot[3])
    quat = Gf.Quatf(rot.GetQuat())
    quat = _quat * quat

    scale = Xformable_dr_params.get("Scale", [1.0, 1.0, 1.0])
    scale = Gf.Vec3f(*scale)

    physicsUtils.set_or_add_translate_op(garment_mesh, translate)
    physicsUtils.set_or_add_orient_op(garment_mesh, quat)
    physicsUtils.set_or_add_scale_op(garment_mesh, scale)

    if return_metadata:
        # create metadata
        vertices = garment_mesh.GetPointsAttr().Get()
        num_verts = len(vertices)

        log.info(f"Created {garment_mesh_path}: garment_instance={metadata['garment_instance']}, num_verts={num_verts}")

        return garment_mesh, metadata
    else:
        return garment_mesh
