
# Common Libraries
import os, sys, mujoco, mediapy, shutil, cv2
import numpy as np
import pandas as pd
from pathlib import Path
import xml.etree.ElementTree as ET
import ipywidgets as widgets
from scipy.spatial.transform import Rotation
from IPython.display import display, clear_output
from scipy.spatial.transform import Rotation as R
from typing import Sequence

# Custom Libraries
from sj_array import reorient_ACS_array
from XML.xml_util import parse_xml_with_includes

# Pose
def euler_to_quat(euler_local: Sequence[float],
                      R0: R = R.from_quat([ 0.0, 0.0, 1.0, 0.0 ])) -> np.ndarray:
    """
    Compute MuJoCo quaternion [w, x, y, z] from local Euler angles [r_x, r_y, r_z] in degrees.

    :param euler_local: Local Euler angles [r_x, r_y, r_z] in degrees
    :param R0: Base cam orientation rotation
    
    :return: Quaternion array in [w, x, y, z] order
    """
    r_local = R.from_euler("xyz", euler_local, degrees=True)
    r_total = R0 * r_local
    q = r_total.as_quat()
    return np.array([ q[3], q[0], q[1], q[2] ])
    
# KeyFrame
def extract_keyframe_qpos(xml_path, key_name = "default-pose"):
    root = ET.parse(xml_path).getroot()

    # MuJoCo qpos order follows joints inside <worldbody>
    joints = []
    for joint in root.find("worldbody").findall(".//joint"):
        name = joint.get("name")
        joint_type = joint.get("type", "hinge")

        if joint_type == "free":
            nq = 7
        elif joint_type == "ball":
            nq = 4
        else:
            nq = 1

        joints.append((name, joint_type, nq))

    key = root.find(f".//key[@name='{key_name}']")
    qpos = [float(x) for x in key.get("qpos").split()]

    rows = []
    idx = 0
    for name, joint_type, nq in joints:
        values = qpos[idx:idx+nq]

        if nq == 1:
            value = values[0]
            rows.append({
                "joint": name,
                "joint_type": joint_type,
                "qpos_index": idx,
                "default_rad": value,
                "default_deg": value * 180 / 3.141592653589793
            })
        else:
            rows.append({
                "joint_angle": name,
                "joint_type": joint_type,
                "qpos_index": idx,
                "default_rad": values,
                "default_deg": None
            })

        idx += nq

    return pd.DataFrame(rows)
    
def write_keyframe(mujoco_model_path: str,
                   output_path: str,
                   key_name: str,
                   qpos: list):
    """
    Write new keyframe to mujoco model

    :param mujoco_model_path: xml path for mujoco model
    :param output_path: output path
    :param key_name: name of qpos
    :param qpos: qpos of keyframe
    """
    # XML Parsing 
    tree = ET.parse(mujoco_model_path)
    root = tree.getroot()
    
    # Qpos
    qpos = np.round(qpos, decimals=3)
    qpos_str = " ".join(map(str, qpos))
    
    # Check whether keyframe tag exists
    keyframe_tag = root.find("keyframe")
    if keyframe_tag is None:
        keyframe_tag = ET.SubElement(root, "keyframe")
    
    # Remove existing keyframe
    for existing_key in keyframe_tag.findall("key"):
        if existing_key.get("name") == key_name:
            keyframe_tag.remove(existing_key)
            
    # Add new key element
    new_key = ET.SubElement(keyframe_tag, "key")
    new_key.set("name", key_name)
    new_key.set("qpos", qpos_str)
    
    # Save
    ET.indent(tree, space = "  ")
    tree.write(output_path, encoding="utf-8", xml_declaration=False)
    print(f"Write {key_name} key to {output_path}")

# Body
def global_axis_to_body_frame(model, data, body_name, axis_global):
    mujoco.mj_forward(model, data)

    body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        body_name
    )

    if body_id < 0:
        raise ValueError(f"body not found: {body_name}")

    R_body_world = data.xmat[body_id].reshape(3, 3)

    axis_body = R_body_world.T @ axis_global
    axis_body = axis_body / np.linalg.norm(axis_body)

    return axis_body

def get_joint_segments(model: mujoco.MjModel, joint_name: str) -> (str, str):
    """
    Get child and parent segment linked by joint 

    :param model: mujoco model
    :param joint_name: name of join

    :return: parent_body_name, child_body_name
    """
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)

    child_body_id = model.jnt_bodyid[joint_id]
    child_body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, child_body_id)
    
    parent_body_id = model.body_parentid[child_body_id]
    parent_body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent_body_id)

    return parent_body_name, child_body_name

def find_child_bodies(path, target_body_name):
    tree = ET.parse(path)
    root = tree.getroot()
    
    target_body = root.find(f".//body[@name='{target_body_name}']")
    
    child_bodies = target_body.findall(".//body")
    child_body_names = [body.get("name") for body in child_bodies]
    return child_body_names
    
# Joint
def calc_dependent_joint_angle(mjc_model: mujoco.MjModel,
                               indep_joint_names: [str],
                               joint_config: pd.Series) -> pd.DataFrame:
    """
    Calculate dependent joint angle based on joint configuration.

    :param mjc_model: MuJoCo model object.
    :param indep_joint_names: List of independent joint names to consider.
    :param joint_config: Joint configuration data with joint names as index.

    :return: DataFrame containing calculation results.
             Columns: indep_joint_i, indep_joint, indep_joint_angle, 
                      dep_joint_i, dep_joint, dep_joint_angle
    """
    # Constants
    JOINT_COUPLING = 2
    ACTIVE = 1

    n_equalities = mjc_model.neq
    joint_names = [mujoco.mj_id2name(mjc_model, mujoco.mjtObj.mjOBJ_JOINT, idx) for idx in range(mjc_model.njnt)]

    # Filter target equality
    is_joint_equalities = mjc_model.eq_type == JOINT_COUPLING
    is_active_equalities = get_equality_active(mjc_model) == ACTIVE
    
    ind_joint_inEqualities = np.array([joint_names[mjc_model.eq_obj2id[equality_i]] for equality_i in range(n_equalities)])
    dep_joint_inEqualities = np.array([joint_names[mjc_model.eq_obj1id[equality_i]] for equality_i in range(n_equalities)])
    
    is_considered = np.isin(ind_joint_inEqualities, indep_joint_names)
    is_target_equalities = is_joint_equalities & is_active_equalities & is_considered
    equalities_idx = np.where(is_target_equalities)[0]
    n_target_equalities = len(equalities_idx)
    
    rows = []
    for i, equality_i in enumerate(equalities_idx):
        # Get independent joint angle
        indep_joint = ind_joint_inEqualities[equality_i]
        indep_joint_angle = joint_config[indep_joint]
    
        # Calculate dependent joint angle based on the independent joint angle
        poly_gains = mjc_model.eq_data[equality_i][:5]
        powers = np.arange(len(poly_gains))
    
        dep_jnt = dep_joint_inEqualities[equality_i]
        dep_joint_angle = np.sum(poly_gains * (indep_joint_angle ** powers))

        # Stack result
        rows.append({
            "indep_joint_i": joint_names.index(indep_joint),
            "indep_joint": indep_joint,
            "indep_joint_angle": indep_joint_angle,
            "dep_joint_i": joint_names.index(dep_jnt),
            "dep_joint": dep_jnt,
            "dep_joint_angle": dep_joint_angle
        })

    results = pd.DataFrame(rows)
    return results

def get_joints(model: mujoco.MjModel) -> pd.DataFrame:
    """
    get joints from mujoco compatible model
    
    :param model: mujoco model
    
    return
        dependent: joint which changes its angle depending on another joint
        independent: joint which changes its angle independently
    """

    # Get all joint names
    all_joint_names = [model.joint(i).name for i in range(model.njnt)]

    # Get dependent joints from equality constraints
    dependent_joint_names = []

    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT:
            joint_id = model.eq_obj1id[i]
            dependent_joint_names.append(model.joint(joint_id).name)

    # Create dataframe
    joint_df = pd.DataFrame(columns=all_joint_names)

    is_dependent = np.array(
        [joint_name in dependent_joint_names for joint_name in all_joint_names]
    )

    joint_df.loc["dependent"] = is_dependent
    joint_df.loc["independent"] = ~is_dependent

    return joint_df
    
def get_joint_ranges(model: mujoco.MjModel) -> pd.DataFrame:
    """
    Get each joint range from mujoco MjModel.

    :param model: mujoco.MjModel instance
    
    :return: dataframe - columns: joint, rows: min, max
    """
    joint_names = []
    ranges = []

    for jnt_id in range(model.njnt):
        if model.jnt_limited[jnt_id]:
            name = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id)
                or f"joint_{jnt_id}"
            )
            joint_names.append(name)
            ranges.append(model.jnt_range[jnt_id])

    if not ranges:
        return pd.DataFrame(index=["min", "max"])

    data_array = np.array(ranges).T
    return pd.DataFrame(data_array, index=["min", "max"], columns=joint_names)

def get_locked_joint_angle(mjc_model: mujoco.MjModel) -> pd.DataFrame:
    """
    Get locked joint angles

    :param mjc_model: mujoco model

    return joint angles(columns: ["joint_i", "joint", "angle"])
    """
    # Constants
    JOINT_COUPLING = 2
    ACTIVE = 1
    joint_names = [mujoco.mj_id2name(mjc_model, mujoco.mjtObj.mjOBJ_JOINT, idx) for idx in range(mjc_model.njnt)]
    
    # Filter target f
    eq_actives = get_equality_active(mjc_model)
    is_locked = (mjc_model.eq_type == JOINT_COUPLING) & (eq_actives == ACTIVE) & (mjc_model.eq_obj2id == -1)
    target_equalitiex_idx = np.where(is_locked)[0]

    # Get locked joints angles
    locked_joints = np.array([joint_names[mjc_model.eq_obj1id[equality_i]] for equality_i in target_equalitiex_idx])
    locked_joints_idx = np.array([mjc_model.eq_obj1id[equality_i] for equality_i in target_equalitiex_idx])
    locked_joint_angles = np.array([mjc_model.eq_data[equality_i][0] for equality_i in target_equalitiex_idx])

    df = pd.DataFrame(np.vstack([locked_joints_idx,
                                 locked_joints,
                                 locked_joint_angles]).T, columns = ["joint_i", "joint", "angle"])
    df = df.astype({
        "joint_i": np.int32,
        "joint": str,
        "angle": np.float64
    })
        
    return df
    
def get_dof_names(model: mujoco.MjModel) -> [str]:
    """
    Get degree of freedom names

    :param model: mujoco model

    return dof names
    """
    n_dof = model.nv
    dof_names = []
    for dof_i in range(n_dof):
        joint_id = model.dof_jntid[dof_i]
        joint_name = model.joint(joint_id).name
        if model.jnt_type[joint_id] in [mujoco.mjtJoint.mjJNT_BALL, mujoco.mjtJoint.mjJNT_FREE]:
            jnt_qveladr = model.jnt_dofadr[joint_id]
            dof_names.append(f"{joint_name}_{dof_i - jnt_qveladr}")
        else:
            dof_names.append(joint_name)
    return dof_names

def get_dependent_joints(model: mujoco.MjModel,
                         target_joint_name: str) -> list[str]:
    """
    Get dependent joint names related to target_joint_name

    :param model: mujoco model
    :param target_joint_name: joint name

    return joint_names
    """
    dependent_joints = []
    
    target_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, target_joint_name)
    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[i] == target_jid:
            dep_jid = model.eq_obj1id[i]
            dep_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, dep_jid)
            dependent_joints.append(dep_name)
            
    return dependent_joints
    
def get_joint_pos(model: mujoco.MjModel, data: mujoco.MjData):
    mujoco.mj_forward(model, data)

    rows = []
    for joint_id in range(model.njnt):
        joint_name = mujoco.mj_id2name(model,
                                       mujoco.mjtObj.mjOBJ_JOINT,
                                       joint_id)

        body_id = model.jnt_bodyid[joint_id]
        body_name = mujoco.mj_id2name(model,
                                      mujoco.mjtObj.mjOBJ_BODY,
                                      body_id)

        body_pos = data.xpos[body_id]
        body_rot = data.xmat[body_id].reshape(3, 3)
        local_pos = model.jnt_pos[joint_id]
        global_pos = body_pos + body_rot @ local_pos
        joint_axis = model.jnt_axis[joint_id]
        
        rows.append({
            "joint_id": joint_id,
            "joint_name": joint_name,
            "parent_body_id": body_id,
            "parent_body_name": body_name,
            "local_x": local_pos[0],
            "local_y": local_pos[1],
            "local_z": local_pos[2],
            "global_x": global_pos[0],
            "global_y": global_pos[1],
            "global_z": global_pos[2],
            "joint_axis_x" : joint_axis[0],
            "joint_axis_y" : joint_axis[1],
            "joint_axis_z" : joint_axis[2],
        })

    return pd.DataFrame(rows)
    
def calc_joint_angle(model: mujoco.MjModel,
                     data: mujoco.MjData,
                     joint_name: str):
    """
    Calculate joint angle from mujoco model

    :param model: mujoco model
    :param data: mujoco data
    :param joint_name: joint name to be searched

    :return: A tuple containing:
        - tuple (str, str): (parent_body_name, child_body_name)
        - float: rotation angle in radian
    """
    # Params
    seq = "xyz"

    # Get parent and child segment
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    parent_body_name, child_body_name = get_joint_segments(model, joint_name)
    child_body_id = model.jnt_bodyid[joint_id]
    parent_body_id = model.body_parentid[child_body_id]

    # Get Orientation
    R_parent = data.xmat[parent_body_id].reshape(3, 3)
    R_child = data.xmat[child_body_id].reshape(3, 3)

    # Calculate angle between parenr and child
    R_relative = R_parent.T @ R_child
    matrix_trace = np.trace(R_relative)
    clipped_value = np.clip((matrix_trace - 1.0) / 2.0, -1.0, 1.0)
    pure_angle_deg = np.arccos(clipped_value)
    
    return (parent_body_name, child_body_name), pure_angle_deg
    
def global_axis_to_joint_local(model, data, joint_name, axis_global):
    mujoco.mj_forward(model, data)

    joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_name
    )

    if joint_id < 0:
        raise ValueError(f"joint not found: {joint_name}")

    body_id = model.jnt_bodyid[joint_id]

    R_body_world = data.xmat[body_id].reshape(3, 3)

    axis_local = R_body_world.T @ axis_global
    axis_local = axis_local / np.linalg.norm(axis_local)

    return axis_local
    
def get_joint_axis_global(model, data, joint_name):
    mujoco.mj_forward(model, data)

    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        raise ValueError(f"joint not found: {joint_name}")

    body_id = model.jnt_bodyid[joint_id]

    axis_local = model.jnt_axis[joint_id]
    R_body_world = data.xmat[body_id].reshape(3, 3)

    axis_global = R_body_world @ axis_local
    axis_global = axis_global / np.linalg.norm(axis_global)

    return axis_global

def get_body_pos(model: mujoco.MjModel, data: mujoco.MjData) -> pd.DataFrame:
    """
    Get body positions

    :param model: mujoco model
    :param data: mujoco data

    :return body position info:
    """
    mujoco.mj_forward(model, data)

    rows = []
    for body_id in range(model.nbody):
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        parent_id = model.body_parentid[body_id]
        parent_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent_id)

        global_pos = data.xpos[body_id]
        rows.append({
            "body_id": body_id,
            "body_name": body_name,
            "parent_id": parent_id,
            "parent_name": parent_name,
            "global_x": global_pos[0],
            "global_y": global_pos[1],
            "global_z": global_pos[2],
        })

    return pd.DataFrame(rows)
    
# Site
def get_site_pos(model: mujoco.MjModel, data: mujoco.MjData):
    mujoco.mj_forward(model, data)
    
    site_rows = []
    for site_id in range(model.nsite):
        site_name = mujoco.mj_id2name(model,
                                      mujoco.mjtObj.mjOBJ_SITE,
                                      site_id)
        
        parent_body_id = model.site_bodyid[site_id]
        parent_body_name = mujoco.mj_id2name(model,
                                             mujoco.mjtObj.mjOBJ_BODY,
                                             parent_body_id)

        local_pos = model.site_pos[site_id]
        global_pos = data.site_xpos[site_id]
        site_rows.append({
            "site_id": site_id,
            "site_name": site_name,
            "parent_body_id": parent_body_id,
            "parent_body_name": parent_body_name,
            "local_x": local_pos[0],
            "local_y": local_pos[1],
            "local_z": local_pos[2],
            "global_x": global_pos[0],
            "global_y": global_pos[1],
            "global_z": global_pos[2],
        })
    df_sites = pd.DataFrame(site_rows)
    return df_sites
    
# Geometry
def extract_geometry_info(xml_path: str) -> pd.DataFrame:
    """
    Extract geometry information from mujoco model

    :param xml_path: mujoco model path

    :return: geometry information
    """
    # Parse xml
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # mesh information: { 'mesh_name': 'file_path_or_filename' }
    mesh_dict = {}
    asset = root.find('asset')
    if asset is not None:
        for mesh in asset.findall('mesh'):
            mesh_name = mesh.get('name')
            mesh_file = mesh.get('file', 'No File Path')  # 파일 경로가 없는 경우 대비
            if mesh_name:
                mesh_dict[mesh_name] = mesh_file

    # search geometry tag
    data_list = []
    worldbody = root.find('worldbody')
    if worldbody is not None:
        for geom in worldbody.iter('geom'):
            geom_mesh = geom.get('mesh')
            geom_name = geom.get('name')

            if geom_name and geom_mesh:
                mesh_file_path = mesh_dict.get(geom_mesh, geom_mesh)
                data_list.append({
                    "geom_name": geom_name,
                    "mesh_file_path": mesh_file_path
                })
    return pd.DataFrame(data_list)

def get_geom_pos(model_path, model, data):
    mujoco.mj_forward(model, data)
    
    rows = []
    for geom_id in range(model.ngeom):
        geom_name = mujoco.mj_id2name(model,
                                      mujoco.mjtObj.mjOBJ_GEOM,
                                      geom_id)
    
        body_id = model.geom_bodyid[geom_id]
        body_name = mujoco.mj_id2name(model,
                                      mujoco.mjtObj.mjOBJ_BODY,
                                      body_id)
    
        local_pos = model.geom_pos[geom_id]
        global_pos = data.geom_xpos[geom_id]
    
        rows.append({
            "geom_id": geom_id,
            "geom_name": geom_name,
            "parent_body_id": body_id,
            "parent_body_name": body_name,
            "local_x": local_pos[0],
            "local_y": local_pos[1],
            "local_z": local_pos[2],
            "global_x": global_pos[0],
            "global_y": global_pos[1],
            "global_z": global_pos[2],
        })
    
    mesh_df = extract_geometry_info(model_path)
    df = pd.merge(pd.DataFrame(rows), mesh_df, on = "geom_name", how = "left")
    
    return df
    
def calc_geom_angle(model: mujoco.MjModel, 
                    data: mujoco.MjData, 
                    geom1_name: str, 
                    geom2_name: str):
    """
    Calculate angle between two geometries

    :param model: mujoco model
    :Param data: mujoco data
    :param geom1_name: geometry name1
    :param geom2_name: geometry name2

    return angle between two geometries (radian) 
    """
    geom1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom1_name)
    geom2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom2_name)

    R_1 = data.geom_xmat[geom1_id].reshape(3, 3)
    R_2 = data.geom_xmat[geom2_id].reshape(3, 3)
    R_relative = R_1.T @ R_2
    
    trace_val = np.trace(R_relative)
    cos_theta = np.clip((trace_val - 1.0) / 2.0, -1.0, 1.0)
    angle_rad = np.arccos(cos_theta)

    return angle_rad

def get_geom_group_info(model: mujoco.MjModel) -> pd.DataFrame:
    """
    Iterate through all geoms in a MuJoCo MjModel and return geom_group and detailed metadata as a DataFrame.

    :param model: mujoco.MjModel instance.
    
    :return: pandas DataFrame containing geom attributes.
    """
    records = []

    for g_id in range(model.ngeom):
        # Geom name and associated body info
        g_name = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g_id)
            or f"geom_{g_id}"
        )
        b_id = model.geom_bodyid[g_id]
        b_name = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_id)
            or f"body_{b_id}"
        )

        # Check whether the body is a mocap body
        is_mocap = model.body_mocapid[b_id] >= 0

        # Retrieve geom type name
        g_type = mujoco.mjtGeom(model.geom_type[g_id]).name.replace(
            "mjGEOM_", ""
        ).lower()

        # Identify referenced mesh name if geom type is mesh
        mesh_name = None
        if model.geom_type[g_id] == mujoco.mjtGeom.mjGEOM_MESH:
            m_id = model.geom_dataid[g_id]
            mesh_name = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, m_id) or ""
            )

        records.append(
            {
                "geom_group": int(model.geom_group[g_id]),
                "geom_id": g_id,
                "geom_name": g_name,
                "body_id": b_id,
                "body_name": b_name,
                "is_mocap": is_mocap,
                "geom_type": g_type,
                "mesh_name": mesh_name,
                "contype": int(model.geom_contype[g_id]),
                "conaffinity": int(model.geom_conaffinity[g_id]),
            }
        )

    df = pd.DataFrame(records)
    return df.sort_values(by=["geom_group", "geom_id"]).reset_index(drop=True)
    
# Muscle
def get_muscle_lengths(model: mujoco.MjModel,
                       joint_configs: pd.DataFrame) -> pd.DataFrame:
    """
    :param model: mujoco model
    :param joint_configs: joint angle configurations

    :return: musclulotendon lengths given configuration
    """
    # Constants
    joint_names = [model.joint(i).name for i in range(model.njnt)]
    actuator_names = [model.actuator(i).name for i in range(model.nu)]
    n_data = len(joint_configs)
    n_muscle = len(actuator_names)
    
    # Make data
    mj_data = mujoco.MjData(model)

    # Filter data having valid joints
    valid_joint_names = [col for col in joint_configs.columns if col in joint_names]
    valid_joint_names_idx = [joint_names.index(joint) for joint in valid_joint_names]

    # Get muscle lengths on each joint configuration
    muscle_length_infos = np.zeros((n_data, n_muscle))
    for i in range(len(joint_configs)):
        mj_data.qpos[valid_joint_names_idx] = joint_configs.iloc[i].to_numpy()[valid_joint_names_idx]
        enforce_equality_constraints(model, mj_data)
        
        muscle_length_info = get_muscle_length(model, mj_data)
        muscle_length_infos[i] = muscle_length_info.values
    muscle_length_infos = pd.DataFrame(muscle_length_infos, columns = actuator_names)
    return muscle_length_infos

def get_muscle_length(model: mujoco.MjModel,
                      data: mujoco.MjData) -> pd.Series:
    """
    Get muscle length on the data

    :param model: mujoco model
    :param data: mujoco data

    return information containing musclulotendon lengths and corresponding musclulotendon
    """
    # Constants
    actuator_names = [model.actuator(i).name for i in range(model.nu)]

    # Set joint configuration
    mujoco.mj_forward(model, data)

    # Get muscle length
    muscle_length = data.actuator_length[:].copy()
    muscle_length = pd.Series(muscle_length, index = actuator_names)
    return muscle_length
    
def get_muscle_length_range(model: mujoco.MjModel) -> pd.DataFrame:
    """
    Get muscle length from mujoco model

    :param model: mujoco model

    return dataframe(columns: muscles, index: min, max) 
    """
    muscle_names = [model.actuator(i).name for i in range(model.nu)]

    result = np.zeros((2, len(muscle_names)))
    for i, muscle_name in enumerate(muscle_names):
        muscle_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, muscle_name)
        length_range = model.actuator_lengthrange[muscle_act_id]
        result[0, i] = length_range[0]
        result[1, i] = length_range[1]
    result_df = pd.DataFrame(result)
    result_df.columns = muscle_names
    result_df.index = ["min", "max"]
    return result_df

def get_muscle_path_world(model_path: str,
                          muscle_name: str,
                          qpos: np.ndarray =None) -> pd.DataFrame:
    """
    Get muscle path in the world coordinate system

    :param model_path: path to the MuJoCo XML model file
    :param muscle_name: name of the muscle (actuator) to extract the path for
    :param qpos: target joint angles

    :return: information containing ordered site names and their 3D world coordinates
    """
    # Load model
    model = mujoco.MjModel.from_xml_path(model_path)
    root = parse_xml_with_includes(model_path)

    # Set joint configuration
    data = mujoco.MjData(model)
    if qpos is not None:
        data.qpos[:] = qpos
    else:
        data.qpos[:] = np.zeros_like(data.qpos)
    mujoco.mj_forward(model, data)

    # Find actuator
    actuator = None
    for elem in root.iter():
        if elem.tag in ["muscle", "general"] and elem.attrib.get("name") == muscle_name:
            actuator = elem
            break

    # Find tendon connected with muscle
    tendon_name = actuator.attrib.get("tendon")
    tendon = None
    for elem in root.findall(".//tendon/*"):
        if elem.attrib.get("name") == tendon_name:
            tendon = elem
            break

    # Extract muscle sites along the muscle path
    rows = []
    for i, child in enumerate(tendon):
        if child.tag == "site":
            site_name = child.attrib["site"]
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            rows.append({
                "order": i,
                "element": "site",
                "site_name": site_name,
                "world_x": data.site_xpos[site_id, 0],
                "world_y": data.site_xpos[site_id, 1],
                "world_z": data.site_xpos[site_id, 2],
            })
        elif child.tag == "geom":
            continue
            rows.append({
                "order": i,
                "element": "geom",
                "geom": child.attrib.get("geom"),
                "sidesite": child.attrib.get("sidesite"),
                "note": "wrapping geom; path point is computed internally by MuJoCo"
            })
    df = pd.DataFrame(rows)
    return df

def get_muscle_path(model_path,
                    muscle_name) -> pd.DataFrame:
    """
    Get muscle sites information along the muscle path in the local coordinate system

    :param model_path: path to the MuJoCo XML model file
    :param muscle_name: name of the muscle to extract the path for

    :return: information containing ordered site names in local coordinate system
    """
    # Load model
    tree = ET.parse(model_path)
    root = tree.getroot()

    def get_body_name(elem):
        parent = {c: p for p in root.iter() for c in p}
        p = parent.get(elem)
        while p is not None:
            if p.tag == "body":
                return p.attrib.get("name")
            p = parent.get(p)
        return None

    # Get site information
    sites = {}
    for s in root.iter("site"):
        name = s.attrib.get("name")
        if name:
            sites[name] = {
                "site_name": name,
                "body": get_body_name(s),
                "pos": s.attrib.get("pos"),
                "size": s.attrib.get("size"),
            }

    # Get actuator information
    actuator = None
    for elem in root.iter():
        if elem.tag in ["muscle", "general"] and elem.attrib.get("name") == muscle_name:
            actuator = elem
            break

    # Get tendon information
    tendon_name = actuator.attrib.get("tendon")
    tendon = None
    for elem in root.findall(".//tendon/*"):
        if elem.attrib.get("name") == tendon_name:
            tendon = elem
            break

    # Concat all the muscle information
    rows = []
    for i, child in enumerate(tendon):
        row = {
            "order": i,
            "element": child.tag,
            "name": child.attrib.get("site") or child.attrib.get("geom"),
            "sidesite": child.attrib.get("sidesite"),
        }

        if child.tag == "site":
            site_info = sites.get(child.attrib.get("site"), {})
            row.update(site_info)

        rows.append(row)

    return pd.DataFrame(rows)

def extract_muscle_bias_params(model) -> pd.DataFrame:
    """
    Extract muscle bias params from mujoco model

    :param model: mujoco model

    :return: muscle param info(columns: l_mt_min, l_mt_max, F_max, F_scale, l_m_min, l_m_max, v_max, fp_max, fv_max, unused)
    """
    muscle_names = [model.actuator(i).name for i in range(model.nu)]
    
    actuator_gainprms = pd.DataFrame(model.actuator_biasprm)
    actuator_gainprms.index = muscle_names
    actuator_gainprms.columns = ["l_mt_min", "l_mt_max", 
                                 "F_max", "F_scale",
                                 "l_m_min", "l_m_max",
                                 "v_max",
                                 "fp_max", "fv_max",
                                 "unused"]
    return actuator_gainprms.T

def calc_passive_force(model_path: str, 
                       actuator_acc0s: np.ndarray, 
                       acutator_lengths: np.ndarray, 
                       actuator_lengthranges: np.ndarray) -> np.ndarray:
    """
    Calculate passive muscle force based on muscle bias parameters in model

    :param model_path: mujoco model path
    :param actuator_acc0s: 
    :param acutator_lengths: muscle lengths
    :param actuator_lengthranges: muscle length range

    return passive muscle forces
    """
    model = mujoco.MjModel.from_xml_path(model_path)
    muscle_bias_param_df = extract_muscle_bias_params(model)
    
    # acc0 = model.actuator_acc0
    # length = mj_data.actuator_length
    # length_range = model.actuator_lengthrange
    
    mt_range = muscle_bias_param_df.loc[["l_mt_min", "l_mt_max"], :].T.to_numpy()
    F_max = muscle_bias_param_df.loc["F_max", :].to_numpy()
    F_scale = muscle_bias_param_df.loc["F_scale", :].to_numpy()
    F_max = np.where(F_scale < 0, F_scale / np.maximum(mujoco.mjMINVAL, actuator_acc0s), F_max)
    l_m_max = muscle_bias_param_df.loc["l_m_max", :].to_numpy()
    fp_max = muscle_bias_param_df.loc["fp_max", :].to_numpy()
    
    # Optimum length
    l0 = (actuator_lengthranges[:, 1] - actuator_lengthranges[:, 0]) / np.maximum(mujoco.mjMINVAL, mt_range[:, 1] - mt_range[:, 0])
    
    # Normalized length
    l = mt_range[:, 0] + (acutator_lengths - actuator_lengthranges[:, 0]) / np.maximum(mujoco.mjMINVAL, l0)
    
    # half-quadratic to (L0+lmax)/2, linear beyond
    b = 0.5 * (1 + l_m_max)
    
    result1 = np.where(l <= 1, 0, np.nan)
    
    x = (l - 1) / np.maximum(mujoco.mjMINVAL, b-1)
    result2 = -F_max * fp_max * 0.5 * x * x
    result2 = np.where(l <= b, result2, result1)
    
    x = (l - b) / np.maximum(mujoco.mjMINVAL, b-1)
    result3 = -F_max * fp_max * (0.5 + x)
    result = np.where(np.isnan(result2), result3, result2)
    return result
    
def extract_muscle_gain_params(model: mujoco.MjModel) -> pd.DataFrame:
    """
    Extract muscle gain parameters

    :param model: mujoco model

    return actuator gain parameters
    """
    muscle_names = [model.actuator(i).name for i in range(model.nu)]
    
    actuator_gainprms = pd.DataFrame(model.actuator_gainprm)
    actuator_gainprms.index = muscle_names
    actuator_gainprms.columns = ["l_mt_min", "l_mt_max", 
                                 "F_max", "F_scale",
                                 "l_m_min", "l_m_max",
                                 "v_max",
                                 "fp_max", "fv_max",
                                 "unused"]
    return actuator_gainprms.T

def calc_muscle_influence_toJoint(model: mujoco.MjModel, qpos: np.ndarray) -> pd.DataFrame:
    """
    Calculate torque acting on each joint when muscle activates maximally

    :param model: mujoco model
    :param qpos: joint angles

    return torque when muscle acts on each joint maximally
    """
    # Initialize model & data
    data = mujoco.MjData(model)
    muscle_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"actuator_{i}" for i in range(model.nu)]
    joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    
    data.qpos[:] = qpos
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    data.act[:] = 0.0
    mujoco.mj_forward(model, data)
    
    # Muscle 
    rows = []
    for i in range(model.nu):
        row = {}
        
        act_adr = model.actuator_actadr[i]
        data.act[act_adr] = 1.0
        mujoco.mj_forward(model, data)

        for j in range(model.njnt):
            joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
            dof = model.jnt_dofadr[j]
            row[joint_name] = data.qfrc_actuator[dof]

        data.act[act_adr] = 0.0
        rows.append(row)
    muscle_influence_df = pd.DataFrame(rows)
    muscle_influence_df.index = muscle_names
    return muscle_influence_df
    
# Moment arm
def get_moment_arm_matrix(model: mujoco.MjModel, data: mujoco.MjData) -> pd.DataFrame:
    """
    Get momentarm from current data ste

    :param model: mujoco model
    :param data: mujoco data

    :return: moment arm dataframe (index: muscle, columns: joint)
    """

    # Constants
    actuator_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    n_acutator = len(actuator_names)
    n_dof = model.nv
    
    # DOF
    dof_names = get_dof_names(model)
    
    # Update geometry
    mujoco.mj_step1(model, data)

    # Get moment arm
    AM = np.zeros((n_acutator, n_dof))
    mujoco.mju_sparse2dense(AM,
                            data.actuator_moment.reshape(-1),
                            data.moment_rownnz,
                            data.moment_rowadr,
                            data.moment_colind.reshape(-1))
    AM_df = pd.DataFrame(AM)
    AM_df.index = actuator_names
    AM_df.columns = dof_names
    return AM_df
    
# Marker
def get_marker_local_position(xml_path: str, target_marker_name: str):
    """
    Get the local relative coordinates (pos) of a specific marker (site) 
    with respect to its parent body from a MuJoCo XML file.

    :param xml_path: Path to the MuJoCo XML file
    :param target_marker_name: Name of the target marker (site) to retrieve
    
    :return: Local [x, y, z] coordinates relative to the parent body (np.ndarray)
    """
    # 1. Parse the XML file
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # 2. Find the <site> tag with the specified name anywhere in the XML tree
    # The './/site[@name=...]' syntax allows efficient global searching within the tree hierarchy.
    marker_tag = root.find(f".//site[@name='{target_marker_name}']")
    
    if marker_tag is None:
        print(f"Error: Marker '{target_marker_name}' could not be found in the XML.")
        return None
        
    # 3. Retrieve the 'pos' attribute (e.g., "0.01096 -0.06496 0.04938")
    pos_str = marker_tag.get("pos")
    
    if pos_str is None:
        print(f"Warning: 'pos' attribute is not defined for marker '{target_marker_name}'. Defaulting to [0, 0, 0].")
        return np.array([0.0, 0.0, 0.0])
        
    # 4. Parse the space-separated string into a float numpy array
    local_pos = np.fromstring(pos_str, sep=' ')
    
    return local_pos
    
# Torque
def get_torque_range(model, qpos: np.ndarray) -> pd.DataFrame:
    """
    Calculate torque range when the model has the pose

    :param model: mujoco model
    :param qpos: joint angles

    return torque range of each joint
    """
    muscle_influence_df = calc_muscle_influence_toJoint(model, qpos)
    joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    
    # Return
    torque_range_df = pd.DataFrame(columns = joint_names)
    for joint_name in joint_names:
        negative_effect_mucle = muscle_influence_df[joint_name][muscle_influence_df[joint_name] < 0]
        positive_effect_mucle = muscle_influence_df[joint_name][muscle_influence_df[joint_name] > 0]
    
        torque_range_df.loc["min", joint_name] = negative_effect_mucle.sum()
        torque_range_df.loc["max", joint_name] = positive_effect_mucle.sum()
        
    return torque_range_df
    
def calculate_muscle_to_joint_torque(model, mj_data, activation = 1.0) -> pd.DataFrame:
    """
    Calculate muscle contribution to joint torque

    :param model: mujoco model
    :param mj_data: mujoco data
    :param activation: muscle activation for simulation

    return joint torque when a muscle activates (columns: muscle, types, joints)
    """
    # Constants
    n_actuators = model.nu
    n_dof = model.nv
    dof_names = get_dof_names(model)
    actuator_names = np.array([model.actuator(i).name for i in range(model.nu)])
    
    # Update geometry information
    mujoco.mj_step1(model, mj_data)
    
    # Calculate active forces
    active_forces = np.zeros(n_actuators)
    passive_forces = np.zeros(n_actuators)
    for act_i in range(n_actuators):
        # Extract target muscle params
        length = mj_data.actuator_length[act_i]
        velocity = mj_data.actuator_velocity[act_i]
        lengthrange = model.actuator_lengthrange[act_i]
        acc0 = model.actuator_acc0[act_i]
        prmb = model.actuator_biasprm[act_i, :9]
        prmg = model.actuator_gainprm[act_i, :9]
        
        # Calculate gain and bias
        bias = mujoco.mju_muscleBias(length, lengthrange, acc0, prmb)
        gain = min(-1.0, mujoco.mju_muscleGain(length, velocity, lengthrange, acc0, prmg))
        
        # Calculate muscle force
        active_forces[act_i] = gain * activation
        passive_forces[act_i] = bias
        
    # Get moment arm
    AM = np.zeros((n_actuators, n_dof))
    mujoco.mju_sparse2dense(AM,
                            mj_data.actuator_moment.reshape(-1),
                            mj_data.moment_rownnz,
                            mj_data.moment_rowadr,
                            mj_data.moment_colind.reshape(-1))
    
    active_torque_contribution = AM * active_forces[:, np.newaxis]
    passive_torque_contribution = AM * passive_forces[:, np.newaxis]
    total_torque_contribution = active_torque_contribution + passive_torque_contribution
    torque_contributions = np.concatenate([active_torque_contribution, passive_torque_contribution, total_torque_contribution],
                                          axis = 0)
    torque_contribution_df = pd.DataFrame(torque_contributions, columns = dof_names)
    torque_contribution_df.insert(0, "types", np.repeat(["Active", "Passive", "Total"], n_actuators))
    torque_contribution_df.insert(0, "muscle", np.tile(actuator_names, 3))
    return torque_contribution_df

def calc_ID_result(model: mujoco.MjModel, data: mujoco.MjData, disable_constraint = True) -> pd.DataFrame:
    """
    Calculate inverse dynamics

    :param model: mujoco model
    :param data: mujoco data
    
    :return: Dataframe (index: kinds of torques, columns: dof_names )
    """
    n_dof = model.nv

    # DOF names
    dof_names = get_dof_names(model)

    # Inverse dynamics
    mujoco.mj_inverse(model, data)

    if disable_constraint:
        old_disableflags = model.opt.disableflags
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
        mujoco.mj_inverse(model, data)
        model.opt.disableflags = old_disableflags
    else:
        mujoco.mj_inverse(model, data)
    
    # Get torque
    torque_matrix = np.row_stack([
        data.qfrc_inverse,
        data.qfrc_smooth,
        data.qfrc_passive,
        data.qfrc_constraint
    ])

    # Result
    columns_names = ["Net_Inverse", "Inertia_Smooth", "Passive_Elastic", "Constraint_Force"]
    torque_df = pd.DataFrame(torque_matrix, index=columns_names, columns=dof_names)
    
    return torque_df
    
# Constraint
def enforce_equality_constraints(model: mujoco.MjModel,
                                 data: mujoco.MjData):
    """
    Enforce equality constraint existing in mujoco model
    
    :param model: mujoco model
    :param data: data
    """
    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and data.eq_active[i]:
            x_jnt = model.eq_obj2id[i]
            y_jnt = model.eq_obj1id[i]
            
            x_adr = model.jnt_qposadr[x_jnt]
            y_adr = model.jnt_qposadr[y_jnt]
            
            coef = model.eq_data[i]  # a0~a4
            x = data.qpos[x_adr]
            x0 = model.qpos0[x_adr]
            y0 = model.qpos0[y_adr]
            dx = x - x0
            data.qpos[y_adr] = (
                y0
                + coef[0]
                + coef[1] * dx
                + coef[2] * dx**2
                + coef[3] * dx**3
                + coef[4] * dx**4
            )
    mujoco.mj_forward(model, data)

def get_equality_active(model):
    if hasattr(model, "eq_active"):
        return model.eq_active
    elif hasattr(model, "eq_active0"):
        return model.eq_active0
        
# Simulation
def get_simulated_img(model: mujoco.MjModel,
                      initial_qpos: np.ndarray,
                      qpos: np.ndarray,
                      moving_joint_names: list = None,
                      azimuth: float = -90,
                      elevation: float = -15,
                      distance: float = 2.0) -> np.ndarray:
    """
    Get simulated image

    :param model: mujoco model
    :param qpos: joint angles having the number of joint corresponding to model's joint numbers
    :param moving_joint_names: joint names to make movement if a joint name is not included in this, it does not make movement
    :param azimuth: camera param
    :param elevation: camera param
    :param distance: camera param

    return img(np.ndarray), mj_data
    """
    # Model configl
    mj_data = mujoco.MjData(model)
    mj_data.qpos[:] = initial_qpos[:]
    joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, idx) for idx in range(model.njnt)]
        
    # Renderer
    renderer = mujoco.Renderer(model, height=400, width=600)
    scene_option = mujoco.MjvOption()
    scene_option.frame = mujoco.mjtFrame.mjFRAME_WORLD

    # Camera
    camera = mujoco.MjvCamera()
    camera.azimuth = azimuth
    camera.elevation = elevation
    camera.distance = distance

    # Set qpos
    moving_joint_names = joint_names if moving_joint_names is None else moving_joint_names
    for joint_name in moving_joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        addr = model.jnt_qposadr[jid]
        mj_data.qpos[addr] = qpos[addr]
        
    # Simulation
    mujoco.mj_fwdPosition(model, mj_data)

    # Get image
    renderer.update_scene(mj_data, camera = camera, scene_option = scene_option)
    return renderer.render(), mj_data

# Mucle
def get_muscle_forceLengths(mjc_model: mujoco.MjModel,
                            muscle_name: str,
                            related_joint_names: list[str],
                            joint_configs: pd.DataFrame,
                            activations: list[float],
                            timestep = 0.005) -> pd.DataFrame:
    """
    Get muscle force and lengths when joint configuration is given

    :param mjc_model: mujoco model
    :param muscle_name: muscle name
    :param related_joint_names: related joint names on muscle
    :param joint_configs: joint angle configurations
    :param activations: value to activate muscle
    :param timestep: time step for forward dynamics
    
    :return: musculotendon forces given configuration, musculotendon lengths given configuration 
    """
    # Constants
    n_activations, n_configs = len(activations), len(joint_configs)
    related_joint_configs = joint_configs[related_joint_names]
    
    # Initialize model
    mjc_data = mujoco.MjData(mjc_model)
    mjc_model.opt.timestep = timestep
    joints_idx = [mujoco.mj_name2id(mjc_model, mujoco.mjtObj.mjOBJ_JOINT, joint_name) for joint_name in related_joint_names]
    muscle_id = mujoco.mj_name2id(mjc_model, mujoco.mjtObj.mjOBJ_ACTUATOR, muscle_name)

    locked_joint_data = get_locked_joint_angle(mjc_model)

    # Calculate muscle forces & lengths
    mtu_forces = np.zeros((n_activations, n_configs))
    mtu_lengths = np.zeros((n_activations, n_configs))
    for act_i, act in enumerate(activations):
        mjc_data.ctrl[muscle_id] = act # set control signal
        mujoco.mj_step(mjc_model, mjc_data)

        for config_i in range(n_configs):
            # Set joint configuration
            joint_config = related_joint_configs.iloc[config_i]
            mjc_data.qpos[:] = 0
            mjc_data.qvel[:] = 0
            mjc_data.qpos[joints_idx] = joint_config.values

            dependent_joint_data = calc_dependent_joint_angle(mjc_model, related_joint_names, joint_config)
            mjc_data.qpos[dependent_joint_data["dep_joint_i"]] = dependent_joint_data["dep_joint_angle"]
            mjc_data.qpos[locked_joint_data["joint_i"]] = locked_joint_data["angle"]

            # Forward dynamics
            mujoco.mj_step(mjc_model, mjc_data)

            # Stack result
            mtu_forces[act_i, config_i] = mjc_data.actuator_force[muscle_id].copy()
            mtu_lengths[act_i, config_i] = mjc_data.actuator_length[muscle_id].copy()
    result = np.concatenate([mtu_forces, mtu_lengths], axis = 0).T
    result = pd.DataFrame(result, columns = ["actuator_force", "mtu_length"])
    return result

def get_muscle_forces(mjc_model: mujoco.MjModel,
                      muscle_name: str,
                      related_joint_names: list[str],
                      joint_configs: pd.DataFrame,
                      activations: list[float],
                      timestep = 0.005) -> pd.DataFrame:
    """
    Get muscle force and lengths when joint configuration is given

    :param mjc_model: mujoco model
    :param muscle_name: muscle name
    :param related_joint_names: related joint names on muscle
    :param joint_configs: joint angle configurations
    :param activations: value to activate muscle
    :param timestep: time step for forward dynamics
    
    :return: musculotendon forces given configuration, musculotendon lengths given configuration 
    """
    # Constants
    n_act, n_configs = len(activations), len(joint_configs)
    related_joint_configs = joint_configs[related_joint_names]
    
    # Initialize model
    mjc_data = mujoco.MjData(mjc_model)
    mjc_model.opt.timestep = timestep
    joints_idx = [mujoco.mj_name2id(mjc_model, mujoco.mjtObj.mjOBJ_JOINT, joint_name) for joint_name in related_joint_names]
    muscle_id = mujoco.mj_name2id(mjc_model, mujoco.mjtObj.mjOBJ_ACTUATOR, muscle_name)

    locked_joint_data = get_locked_joint_angle(mjc_model)

    # Calculate muscle forces & lengths
    mtu_act = np.zeros(n_act * n_configs)
    mtu_len = np.zeros(n_act * n_configs)
    mtu_active_force = np.zeros(n_act * n_configs)
    mtu_passive_force = np.zeros(n_act * n_configs)
    mtu_total_force = np.zeros(n_act * n_configs)

    for config_i in range(n_configs):
        # Set joint configuration
        joint_config = related_joint_configs.iloc[config_i]
        mjc_data.qpos[:] = 0
        mjc_data.qvel[:] = 0
        mjc_data.qpos[joints_idx] = joint_config.values

        dependent_joint_data = calc_dependent_joint_angle(mjc_model, related_joint_names, joint_config)
        if len(dependent_joint_data) > 0:
            mjc_data.qpos[dependent_joint_data["dep_joint_i"]] = dependent_joint_data["dep_joint_angle"]
            mjc_data.qpos[locked_joint_data["joint_i"]] = locked_joint_data["angle"]
    
        for act_i, act in enumerate(activations):
            mjc_data.ctrl[muscle_id] = act # set control signal
            mujoco.mj_forward(mjc_model, mjc_data)

            # Stack result
            data_i = config_i * n_act + act_i
            mtu_act[data_i] = act
            mtu_len[data_i] = mjc_data.actuator_length[muscle_id].copy()
            
            force_info = calc_muscle_force(model = mjc_model,
                                           data = mjc_data,
                                           muscle_name = muscle_name,
                                           activation = act)
            
            mtu_active_force[data_i] = force_info["active_force"]
            mtu_passive_force[data_i] = force_info["passive_force"]
            mtu_total_force[data_i] = force_info["total_force"]
            
    result = pd.DataFrame({
        "activation": mtu_act,
        "mtu_len": mtu_len,
        "active_force": mtu_active_force,
        "passive_force": mtu_passive_force,
        "total_force": mtu_total_force,
    })
    
    return result

def calc_muscle_force(model: mujoco.MjModel,
                      data: mujoco.MjData,
                      muscle_name: str,
                      activation: float) -> dict:
    """
    Calculate muscle force based on mujoco muscle parameter

    :param model: mujoco model
    :param data: model state
    :param muscle_name: actuator name
    :param activation: activation value

    return dictionary
        - k: active_force
        - k: passive_force
        - k: total_force
    """
    mujoco.mj_forward(model, data)
    
    # Actuator info
    actuator_names = [model.actuator(i).name for i in range(model.nu)]
    actuator_i = actuator_names.index(muscle_name)

    # Muscle info
    length = data.actuator_length[actuator_i]
    velocity = data.actuator_velocity[actuator_i]
    lengthrange = model.actuator_lengthrange[actuator_i]
    acc0 = model.actuator_acc0[actuator_i]
    prmb = model.actuator_biasprm[actuator_i, :9]
    prmg = model.actuator_gainprm[actuator_i, :9]

    # Get gain and bias
    gain = mujoco.mju_muscleGain(length, velocity, lengthrange, acc0, prmg)
    bias = mujoco.mju_muscleBias(length, lengthrange, acc0, prmb)
    
    return {
        "active_force" : gain * activation,
        "passive_force" : bias,
        "total_force" : gain * activation + bias,
    }
    
# Verification
def calc_actuator_force_manually(model: mujoco.MjModel,
                                 mj_data: mujoco.MjData) -> np.ndarray:
    """
    Calculate actuator force manually

    :param model: mujoco model
    :param mj_data: model state

    :return: actuator force generated on each joint
    """
    moment_arm_mat = get_moment_arm_matrix(model, mj_data)
    manual_qfrc = np.dot(mj_data.actuator_force * model.actuator_gear[:, 0], moment_arm_mat)
    return manual_qfrc

def calc_qfrc_inverse_manually(M,
                               qacc,
                               qfrc_bias,
                               qfrc_passive,
                               qfrc_constraint):
    """
    Calculate joint torque from basis torque and inertia information

    - (M * acceleration) + bias - passive - constraint
    
    :param M: inertia matrix
    :param qacc: acceleration acting on the joint
    :param qfrc_bias:
    :param qfrc_passive: torque from passive muscle element
    :param qfrc_constraint: torque from constraint
    """
    qfrc_inverse_manual = (M @ qacc) + qfrc_bias - qfrc_passive - qfrc_constraint
    return qfrc_inverse_manual

def calculate_muscle_force_manually(model,
                                    mj_data,
                                    activation = 1.0) -> pd.DataFrame:
    """
    Calculate muscle force

    - active force: gain * muscle activation
    - passive force: bias
    
    :param model: mujoco model
    :param mj_data: mujoco data
    :param activation: muscle activation for simulation

    return muscle forces (columns: muscle, index: Active, Passive)
    """
    # Constants
    n_actuators = model.nu
    actuator_names = np.array([model.actuator(i).name for i in range(model.nu)])
    
    # Update geometry information
    mujoco.mj_step1(model, mj_data)
    
    # Calculate active forces
    active_forces = np.zeros(n_actuators)
    passive_forces = np.zeros(n_actuators)
    for act_i in range(n_actuators):
        # Extract target muscle params
        length = mj_data.actuator_length[act_i]
        velocity = mj_data.actuator_velocity[act_i]
        lengthrange = model.actuator_lengthrange[act_i]
        acc0 = model.actuator_acc0[act_i]
        prmb = model.actuator_biasprm[act_i, :9]
        prmg = model.actuator_gainprm[act_i, :9]
        
        # Calculate gain and bias
        bias = mujoco.mju_muscleBias(length, lengthrange, acc0, prmb)
        gain = mujoco.mju_muscleGain(length, velocity, lengthrange, acc0, prmg)
        
        # Calculate muscle force
        active_forces[act_i] = gain * activation
        passive_forces[act_i] = bias
    muscle_forces = np.vstack([active_forces, passive_forces])
    
    muscle_forces_df = pd.DataFrame(muscle_forces, columns = actuator_names)
    muscle_forces_df.index = ["Active", "Passive"]
    return muscle_forces_df

# Viewer
def display_qpos_viewer(
    model,
    qposes,
    marker_group = 4,
    marker_default_class="marker",
    height=400,
    width=600,
    framewidth=0.1,
    framelength=1.0,
    init_lookat=(0, 0, 0),
    init_camera=(2.5, -90, -90),
):
    # Model
    model.vis.scale.framewidth = framewidth
    model.vis.scale.framelength = framelength
    data = mujoco.MjData(model)

    # Marker group from XML
    for s_id in range(model.nsite):
        s_name = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, s_id) or ""
        )
        if marker_default_class.lower() in s_name.lower():
            marker_group = int(model.site_group[s_id])
            break

    # Render
    renderer = mujoco.Renderer(model, height=height, width=width)

    # Camera
    camera = mujoco.MjvCamera()

    # Scene option
    scene_option = mujoco.MjvOption()
    scene_option.frame = mujoco.mjtFrame.mjFRAME_WORLD
    scene_option.sitegroup[:] = 0
    scene_option.sitegroup[marker_group] = 1
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True

    output_area = widgets.Output()

    # Widgets
    img_slider = widgets.IntSlider(
        value=0,
        min=0,
        max=len(qposes) - 1,
        step=1,
        description="img:",
    )

    x_slider = widgets.FloatSlider(
        value=init_lookat[0],
        min=-1.0,
        max=1.0,
        step=0.01,
        description="look X:",
    )
    y_slider = widgets.FloatSlider(
        value=init_lookat[1],
        min=-1.0,
        max=1.0,
        step=0.01,
        description="look Y:",
    )
    z_slider = widgets.FloatSlider(
        value=init_lookat[2],
        min=-1.0,
        max=1.0,
        step=0.01,
        description="look Z:",
    )

    c_dist = widgets.FloatSlider(
        value=init_camera[0],
        min=0.0,
        max=10.0,
        step=0.1,
        description="Cam Dist",
        continuous_update=False,
    )
    c_azim = widgets.FloatSlider(
        value=init_camera[1],
        min=-180,
        max=180,
        step=1,
        description="Cam Azim",
        continuous_update=False,
    )
    c_elev = widgets.FloatSlider(
        value=init_camera[2],
        min=-90,
        max=90,
        step=1,
        description="Cam Elev",
        continuous_update=False,
    )

    def update(i, x, y, z, cam_dist, cam_azim, cam_elev):
        data.qpos[:] = qposes[i]
        mujoco.mj_forward(model, data)

        camera.lookat[:] = [x, y, z]
        camera.distance = cam_dist
        camera.azimuth = cam_azim
        camera.elevation = cam_elev

        renderer.update_scene(
            data,
            scene_option=scene_option,
            camera=camera,
        )

        pixels = renderer.render()

        with output_area:
            clear_output(wait=True)
            mediapy.show_image(pixels)

    ui = widgets.VBox([
        img_slider,
        widgets.HBox([x_slider, y_slider, z_slider]),
        widgets.HBox([c_dist, c_azim, c_elev]),
    ])

    out = widgets.interactive_output(
        update,
        {
            "i": img_slider,
            "x": x_slider,
            "y": y_slider,
            "z": z_slider,
            "cam_dist": c_dist,
            "cam_azim": c_azim,
            "cam_elev": c_elev,
        },
    )

    display(widgets.VBox([ui, output_area, out]))

# Torque
def calc_torque_ranges(model_path: str,
                       qpos_data: pd.DataFrame,
                       target_joint_names: list[str]):
    """
    Calculate torque ranges over the qpos time series

    :param model_path: model path
    :param qpos_data: qpos data
    :param target_joint_names: joint names
    """
    # Model
    model = mujoco.MjModel.from_xml_path(model_path)
    mj_data = mujoco.MjData(model)
    joint_names = np.array([model.joint(i).name for i in range(model.njnt)])
    muscle_names = np.array([model.actuator(i).name for i in range(model.nu)])

    # Constants
    n_data = len(qpos_data)
    n_target_joint = len(target_joint_names)
    n_muscle = len(muscle_names)
    
    # Calculate muscle contribution to each torque
    total_muscle_torques = np.zeros((n_data, n_muscle, n_target_joint))
    for data_i in range(n_data):
        qpos = qpos_data[joint_names].iloc[data_i].to_numpy()
        mj_data.qpos[:] = qpos
        mujoco.mj_forward(model, mj_data)
        
        # Activation torque
        MA_to_torque = calculate_muscle_to_joint_torque(model = model,
                                                        mj_data = mj_data,
                                                        activation = 1.0)
        
        total_MA_to_torque = MA_to_torque[MA_to_torque["types"] == "Total"]
        total_muscle_torques[data_i] = total_MA_to_torque[target_joint_names]

    # Calculate torque range
    total_min_torques = np.sum(np.where(total_muscle_torques < 0, total_muscle_torques, 0), axis=1)
    total_max_torques = np.sum(np.where(total_muscle_torques > 0, total_muscle_torques, 0), axis=1)

    # Organize result    
    columns = pd.MultiIndex.from_product([["Min", "Max"], target_joint_names], names=["Bound", "Joint"])
    merged_torques = np.hstack([total_min_torques, total_max_torques])
    torque_range_df = pd.DataFrame(merged_torques, columns = columns, index = qpos_data.index)
        
    return torque_range_df

def get_muscle_path_locations(model: mujoco.MjModel,
                              data: mujoco.MjData,
                              muscle_name: str) -> np.ndarray:
    """
    get muscle path locations from mujoco model

    :param model: mujoco model
    :param data: mujoco data
    :param muscle_name: muscle actuator name

    return
        path_locations: n_site x 3 world positions of muscle path sites
    """
    actuator_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        muscle_name,
    )
    if actuator_id < 0:
        raise ValueError(f"Cannot find actuator: {muscle_name}")

    tendon_id = model.actuator_trnid[actuator_id, 0]
    if tendon_id < 0:
        raise ValueError(f"Actuator {muscle_name} is not connected to tendon")

    site_ids = []

    adr = model.tendon_adr[tendon_id]
    num = model.tendon_num[tendon_id]

    for i in range(adr, adr + num):
        if model.wrap_type[i] == mujoco.mjtWrap.mjWRAP_SITE:
            site_ids.append(model.wrap_objid[i])

    path_locations = np.array([
        data.site_xpos[site_id].copy()
        for site_id in site_ids
    ])

    return path_locations

def get_all_muscle_paths(model: mujoco.MjModel,
                         data: mujoco.MjData) -> (np.ndarray, np.ndarray):
    """
    Get all muscle's paths

    :param model: mujoco model
    :param data: mujoco data

    return muscle path labels, muscle path locations
    """
    # Load muscle names
    muscle_names = [ model.actuator(i).name for i in range(model.nu) if model.actuator(i).name is not None ]

    # Get muscle path across muscles
    muscle_path_locs = []
    muscle_path_point_names = []
    for muscle_name in muscle_names:
        locs = get_muscle_path_locations(model, data, muscle_name)
    
        muscle_path_locs.append(locs)
        muscle_path_point_names.append([
            f"{muscle_name}_path_{i}"
            for i in range(len(locs))
        ])
    muscle_path_locs = np.concatenate(muscle_path_locs, axis = 0)
    muscle_path_point_names = np.concatenate(muscle_path_point_names, axis = 0)

    return muscle_path_point_names, muscle_path_locs

def torque_sim_by_RA(model,
                     qpos,
                     n_samples = 5000) -> pd.DataFrame:
    """
    Make torques when the muscle actives randomly

    :param model: mujoco model
    :param qpos: joint angles
    :param n_samples: #sample to generate random torque

    return torques geneated by random activation of muscles
    """
    mj_data = mujoco.MjData(model)
    
    joint_names = np.array([model.joint(i).name for i in range(model.njnt)])
    
    acts = np.random.rand(n_samples, model.nu)
    torques = []
    for act in acts:
        mj_data.qpos[:] = qpos
        mj_data.qvel[:] = 0
        mj_data.act[:] = act
        mujoco.mj_forward(model, mj_data)
    
        torques.append(mj_data.qfrc_actuator.copy())
    torques = np.array(torques)

    result = pd.DataFrame(torques, columns = joint_names)
    return result

class StaticOpt_ID_constraint:
    def __init__(self, 
                 model: mujoco.MjModel,
                 joint_names: list[str],
                 indep_joint_names: list[str]):
        # Initialize model & data
        self.model = model
        self.test_data = mujoco.MjData(model)

        # Initialize joint information
        self.target_joint_indices = [joint_names.index(name) for name in indep_joint_names]

        # Initialize muscle information
        self.n_actuators = model.nu
        
    def _update_simulation(self,
                           act: np.ndarray,
                           qpos: np.ndarray,
                           qvel: np.ndarray,
                           qforce: np.ndarray):
        # Update mujoco simulation
        self.test_data.qpos[:] = qpos
        self.test_data.qvel[:] = qvel
        self.test_data.act[:] = act
        mujoco.mj_forward(self.model, self.test_data)

        # Calcualte error
        calculated_qforce = self.test_data.qfrc_actuator

        return calculated_qforce - qforce

    def loss_fn(self,
                act: np.ndarray):
        return 0.5 * np.sum(act**2)
        
    def optimize(self,
                 data: mujoco.MjData,
                 qvel: np.ndarray,
                 qforce: np.ndarray,
                 max_iter: int = 100,
                 constraint_tolerance: float = 1e-3,
                 initial_act: np.ndarray = None):
        
        # Qpos Data
        qpos = data.qpos.copy()

        # Initial values for optimization
        if initial_act is None:
            initial_act = np.full(self.n_actuators, 0.5)

        # Define constraints
        def constraint_fn(act):
            error = self._update_simulation(act, qpos, qvel, qforce)[self.target_joint_indices]
            return np.concatenate([constraint_tolerance - error, error + constraint_tolerance])
            
        constraints = [{
            'type': 'ineq', 
            'fun': constraint_fn
        }]

        bounds = [(0.0, 1.0) for _ in range(self.n_actuators)]
        result = minimize(self.loss_fn,
                          x0=initial_act,
                          method="SLSQP",
                          bounds=bounds,
                          constraints=constraints,
                          options={"maxiter": max_iter, "disp": False, "eps": 1e-4})

        # Calculate torque error & loss
        torque_error = self._update_simulation(result.x, qpos, qvel, qforce)
        loss = self.loss_fn(result.x)

        return loss, torque_error, result

class StaticOpt_ID_loss:
    def __init__(self, 
                 model: mujoco.MjModel,
                 joint_names: list[str],
                 indep_joint_names: list[str],
                 torque_weight: float = 1.0):
        # Initialize model & data
        self.model = model
        self.test_data = mujoco.MjData(model)

        # Initialize joint information
        self.target_joint_indices = [joint_names.index(name) for name in indep_joint_names]

        # Initialize muscle information
        self.n_actuators = model.nu
        self.torque_weight = torque_weight
        
    def _update_simulation(self,
                           qpos: np.ndarray,
                           qvel: np.ndarray,
                           qforce: np.ndarray,
                           act: np.ndarray):
        # Update mujoco simulation
        self.test_data.qpos[:] = qpos
        self.test_data.qvel[:] = qvel
        self.test_data.act[:] = act
        mujoco.mj_forward(self.model, self.test_data)

    def torque_error(self, qpos, qvel, qforce, act):
        self._update_simulation(qpos, qvel, qforce, act)
        calculated_qforce = self.test_data.qfrc_actuator.copy()
        return calculated_qforce - qforce

    def loss_fn(self, act, qpos, qvel, qforce):
        # Activation loss
        act_loss = np.sum(act**2)

        # Torque error loss
        torque_error = self.torque_error(qpos, qvel, qforce, act)
        torque_error = torque_error[self.target_joint_indices]
        torque_loss = np.sum(torque_error**2)

        return act_loss + self.torque_weight * torque_loss
        
    def optimize(self,
                 data: mujoco.MjData,
                 qvel: np.ndarray,
                 qforce: np.ndarray,
                 max_iter: int = 100,
                 initial_act: np.ndarray = None):
        
        qpos = data.qpos.copy()

        if initial_act is None:
            initial_act = np.full(self.n_actuators, 0.5)

        bounds = [(0.0, 1.0) for _ in range(self.n_actuators)]

        result = minimize(
            self.loss_fn,
            x0=initial_act,
            args=(qpos, qvel, qforce),
            method="SLSQP",
            bounds=bounds,
            options={"maxiter": max_iter, "disp": False, "eps": 1e-4}
        )

        torque_error = self.torque_error(qpos, qvel, qforce, result.x)
        loss = self.loss_fn(result.x, qpos, qvel, qforce)

        return loss, torque_error, result

def inspect_constraint_force_df(model, data):
    """
    Inspect constraint force
    """
    rows = []

    constraint_type_names = {
        mujoco.mjtConstraint.mjCNSTR_EQUALITY: "EQUALITY",
        mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF: "FRICTION_DOF",
        mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON: "FRICTION_TENDON",
        mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT: "LIMIT_JOINT",
        mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON: "LIMIT_TENDON",
        mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS: "CONTACT_FRICTIONLESS",
        mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL: "CONTACT_PYRAMIDAL",
        mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC: "CONTACT_ELLIPTIC",
    }

    for i in range(data.nefc):
        ctype = data.efc_type[i]
        cid = data.efc_id[i]
        cname = constraint_type_names.get(ctype, str(ctype))

        source_name = None
        geom1 = None
        geom2 = None

        if ctype == mujoco.mjtConstraint.mjCNSTR_EQUALITY:
            source_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_EQUALITY, cid
            )

        elif ctype == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT:
            source_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_JOINT, cid
            )

        elif ctype == mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON:
            source_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_TENDON, cid
            )

        elif ctype in [
            mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS,
            mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL,
            mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC,
        ]:
            contact = data.contact[cid]
            geom1 = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1
            )
            geom2 = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2
            )
            source_name = f"{geom1} - {geom2}"

        rows.append({
            "efc_i": i,
            "constraint_type": cname,
            "constraint_id": cid,
            "source_name": source_name,
            "pos_violation": data.efc_pos[i],
            "vel_violation": data.efc_vel[i],
            "constraint_force": data.efc_force[i],
            "geom1": geom1,
            "geom2": geom2,
        })

    return pd.DataFrame(rows)

# Mesh
def get_mesh_names(mj_model: mujoco.MjModel) -> np.ndarray:
    """
    Extracts mesh names in MuJoCo model

    :param mj_model: mujoco.MjModel instance containing static model definitions.

    return mesh names of mujoco model
    """
    mesh_names = []
    for i in range(mj_model.nmesh):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_MESH, i)
        if name:  # 이름이 지정되어 있는 경우 추가
            mesh_names.append(name)
    return np.array(mesh_names)
    
def get_mesh(mj_model: mujoco.MjModel, 
             mj_data: mujoco.MjData,
             mesh_name: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Extracts mesh geometry from a MuJoCo model and transforms vertices
    into the global world coordinate frame based on real-time simulation state.

    Handles cases where multiple geoms reference the same mesh resource,
    returning an array of shape (N_geoms, N_vertices, 3).

    :param mj_model: mujoco.MjModel instance containing static model definitions.
    :param mj_data: mujoco.MjData instance containing dynamic simulation states.
    :param mesh_name: Name of the target mesh asset defined in the MJCF model.
    :return:
        - vertices_worlds: Transformed vertices in world coordinates with shape (N_geoms, V, 3).
        - faces: Triangle vertex indices with shape (F, 3).
    """
    # -------------------------------------------------------------
    # 1. Resolve mesh asset ID and retrieve local vertex positions
    # -------------------------------------------------------------
    # Query the unique integer ID corresponding to the mesh name
    mesh_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_MESH, mesh_name)

    # Starting address and count within the contiguous 1D vertex buffer (mj_model.mesh_vert)
    vert_adr = mj_model.mesh_vertadr[mesh_id]
    vert_num = mj_model.mesh_vertnum[mesh_id]

    # Extract vertex coordinates defined in the mesh's local frame: shape = (V, 3)
    vertices = mj_model.mesh_vert[vert_adr : vert_adr + vert_num].copy()

    # -------------------------------------------------------------
    # 2. Retrieve face topology (triangle indices)
    # -------------------------------------------------------------
    # Starting address and count within the contiguous 1D face buffer (mj_model.mesh_face)
    face_adr = mj_model.mesh_faceadr[mesh_id]
    face_num = mj_model.mesh_facenum[mesh_id]

    # Extract vertex index triplets for each triangular face: shape = (F, 3)
    faces = mj_model.mesh_face[face_adr : face_adr + face_num].copy()

    # -------------------------------------------------------------
    # 3. Transform vertices to the world coordinate frame
    # -------------------------------------------------------------
    # Find all geom IDs referencing this mesh asset (geom_type == MESH and geom_dataid == mesh_id)
    geom_ids = np.where(
        (mj_model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
        & (mj_model.geom_dataid == mesh_id)
    )[0]

    n_geoms = len(geom_ids)
    # Allocate storage for world-space vertices across all referencing geoms: shape = (N_geoms, V, 3)
    vertices_worlds = np.zeros((n_geoms, len(vertices), 3))

    for i, geom_id in enumerate(geom_ids):
        # Global position of the geom in world coordinates: shape = (3,)
        geom_pos = mj_data.geom_xpos[geom_id]

        # Global orientation matrix (row-major 9-element array reshaped to 3x3)
        geom_rot = mj_data.geom_xmat[geom_id].reshape(3, 3)

        # Apply rigid body forward kinematics: V_world = V_local @ R^T + p
        vertices_worlds[i] = vertices @ geom_rot.T + geom_pos

    return vertices_worlds, faces

# Camera
def get_intrinsic_matrix(mj_model: mujoco.MjModel, 
                         cam_id: int, 
                         width: int, 
                         height: int) -> np.ndarray:
    """
    Compute the standard camera intrinsic matrix (K).

    :param mj_model: mujoco.MjModel instance
    :param cam_id: int, target camera ID
    :param width: int, rendering image width in pixels
    :param height: int, rendering image height in pixels
  
    :return: numpy.ndarray, 3x3 intrinsic matrix K
    """
    # Check if calibrated camera intrinsics (fx, fy) are stored in the model
    if hasattr(mj_model, 'cam_intrinsic') and mj_model.cam_intrinsic[cam_id, 0] > 0:
        fx = mj_model.cam_intrinsic[cam_id, 0]
        fy = mj_model.cam_intrinsic[cam_id, 1]
        cx = mj_model.cam_intrinsic[cam_id, 2] if mj_model.cam_intrinsic[cam_id, 2] > 0 else width / 2.0
        cy = mj_model.cam_intrinsic[cam_id, 3] if mj_model.cam_intrinsic[cam_id, 3] > 0 else height / 2.0
    else:
        # Get vertical field of view (fovy) in degrees from the model
        fovy_deg = mj_model.cam_fovy[cam_id]

        # Calculate focal lengths (fx, fy) based on the pinhole camera model
        f = (height / 2.0) / np.tan(np.radians(fovy_deg) / 2.0)
        fx, fy = f, f

        # Principal point coordinates (cx, cy) at the center of the image
        cx = width / 2.0
        cy = height / 2.0

    # Construct the 3x3 intrinsic matrix K
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    
    return K

def get_extrinsic_matrix(mj_data: mujoco.MjData, 
                         cam_id: int) -> np.ndarray:
    """
    Compute the 4x4 camera extrinsic matrix [R | T].

    :param mj_data: mujoco.MjData instance
    :param cam_id: int, target camera ID 
    
    :return: numpy.ndarray, 4x4 extrinsic matrix [R | T]
    """
    # Extract position (Translation T) in world coordinates
    pos = mj_data.cam_xpos[cam_id]

    # Extract rotation matrix R (MuJoCo stores it as a 1D array of 9 elements)
    R_mujoco = mj_data.cam_xmat[cam_id].reshape(3, 3)

    # Set extrinsic matrix
    extrinsic_matrix = np.eye(4, dtype=np.float64)
    extrinsic_matrix[:3, :3] = R_mujoco
    extrinsic_matrix[:3, 3] = pos
    
    return extrinsic_matrix

def proj_camera(model: mujoco.MjModel, 
                data: mujoco.MjData, 
                cam_id: int, 
                img_width: int, 
                img_height: int, 
                pos_array: np.ndarray):
    """
    Project 3D world coordinates onto 2D image pixel coordinates using a pinhole camera model.
    
    :param model: MuJoCo model instance (mjModel).
    :param data: MuJoCo data instance (mjData) containing current kinematic states.
    :param cam_id: Integer identifier of the target camera.
    :param img_width: Rendered image width in pixels.
    :param img_height: Rendered image height in pixels.
    :param pos_array: Array of 3D points in world coordinates with shape (N, 3).
    :return: uv: Array of 2D pixel coordinates (u, v) with shape (N, 2). Points
                 behind the camera are filled with np.nan.
    """
    # Compute intrinsic and extrinsic matrices
    K = get_intrinsic_matrix(model, cam_id, img_width, img_height)
    c2w = get_extrinsic_matrix(data, cam_id)

    # Transform World Coordinates to Camera Coordinates
    w2c = np.linalg.inv(c2w)
    ones = np.ones((len(pos_array), 1))
    point_cam = np.c_[pos_array, ones] @ w2c.T  # Shape: (N, 4)

    # Extract coordinates in camera frame (MuJoCo convention: forward is -Z, up is +Y)
    x_c, y_c, z_c = point_cam[:, 0], point_cam[:, 1], point_cam[:, 2]
    
    # Valid mask for points in front of the camera (Z_cam < 0 in MuJoCo)
    front_mask = z_c < 0
    depth = -z_c

    # Avoid zero division using safe depth
    safe_depth = np.where(front_mask, depth, 1.0)

    # Standard pinhole projection mapping to image pixel space
    u = K[0, 0] * (x_c / safe_depth) + K[0, 2]
    v = -K[1, 1] * (y_c / safe_depth) + K[1, 2]

    # Assign NaN to points that lie behind the camera
    u = np.where(front_mask, u, np.nan)
    v = np.where(front_mask, v, np.nan)

    uv = np.stack([u, v], axis=1)  # Shape: (N, 2)
    return uv

def proj_camera_from_render(model: mujoco.MjModel,
                            data: mujoco.MjData,
                            renderer: mujoco.Renderer,
                            scene_option: mujoco.MjvOption,
                            cam_id: int,
                            site_names: list,
                            site_size: float = 0.005,
                            min_visible_pixels: int = 4):
    """Track 2D marker site positions directly from rendered image with occlusion check.

    Only detects markers that are ACTUALLY VISIBLE on the screen in the given scene_option.
    Markers that are occluded by other geoms/bodies or outside the camera view are
    returned as [np.nan, np.nan].

    :param model: MuJoCo model instance (MjModel).
    :param data: MuJoCo data instance (MjData).
    :param renderer: MuJoCo renderer instance (mujoco.Renderer).
    :param scene_option: MuJoCo scene option (MjvOption).
    :param cam_id: Integer identifier of the target camera.
    :param site_names: List of site names to track.
    :param site_size: Radius of marker sphere in meters (default: 0.005 = 5mm).
    :param min_visible_pixels: Minimum visible pixel count to consider a marker unoccluded.

    :return: pd.DataFrame with columns ['site_name', 'X', 'Y']
    """
    orig_rgba = model.site_rgba.copy()
    orig_size = model.site_size.copy()

    # Hide all sites to render the reference background scene
    model.site_rgba[:, 3] = 0.0
    renderer.update_scene(data, camera=cam_id, scene_option=scene_option)
    base_rgb = renderer.render()

    site_coords = {}
    for s_name in site_names:
        s_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s_name)
        if s_id == -1:
            site_coords[s_name] = [np.nan, np.nan]
            continue

        # Render ONLY this single site as bright red with user's scene_option (geoms present for occlusion)
        model.site_rgba[s_id] = [1.0, 0.0, 0.0, 1.0]
        model.site_size[s_id][0] = site_size

        renderer.update_scene(data, camera=cam_id, scene_option=scene_option)
        site_rgb = renderer.render()

        # Turn it back off
        model.site_rgba[s_id][3] = 0.0

        # Calculate differential: only visible pixels of this site will differ from base_rgb
        diff = np.abs(site_rgb.astype(np.int16) - base_rgb.astype(np.int16))
        diff_max = np.max(diff, axis=2)
        changed_pixels = np.sum(diff_max > 20)

        # If occluded by a geom/body or out of frame, changed_pixels will be 0 (or below threshold)
        if changed_pixels < min_visible_pixels:
            site_coords[s_name] = [np.nan, np.nan]
            continue

        mask = (diff_max > 20).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            largest = max(contours, key=cv2.contourArea)
            M = cv2.moments(largest)
            if M["m00"] > 0:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
                site_coords[s_name] = [cx, cy]
                continue

        site_coords[s_name] = [np.nan, np.nan]

    # Restore original site settings in the model
    model.site_rgba[:] = orig_rgba
    model.site_size[:] = orig_size

    # Construct DataFrame preserving the original input site_names order
    coords = np.array([site_coords[s] for s in site_names])
    df = pd.DataFrame(coords, columns=["X", "Y"])
    df.insert(0, "site_name", site_names)

    return df

def proj_camera_from_objects(model: mujoco.MjModel,
                             data: mujoco.MjData,
                             cam_id: int,
                             img_width: int,
                             img_height: int,
                             site_names: list = None,
                             body_names: list = None) -> pd.DataFrame:
    """Project 3D world coordinates of sites and body origins directly onto 2D image coordinates.

    :param model: MuJoCo model instance (MjModel).
    :param data: MuJoCo data instance (MjData) containing current kinematic states.
    :param cam_id: Integer identifier of the target camera.
    :param img_width: Rendered image width in pixels.
    :param img_height: Rendered image height in pixels.
    :param site_names: List of site names to track.
    :param body_names: List of body names to track.
    :return: pd.DataFrame with columns ['name', 'type', 'X', 'Y'].
    """
    site_names = site_names or []
    body_names = body_names or []

    names = []
    types = []
    coords_3d = []

    # 1. Collect 3D world positions of sites
    for s_name in site_names:
        names.append(s_name)
        types.append("site")
        s_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s_name)
        if s_id != -1:
            coords_3d.append(data.site_xpos[s_id])
        else:
            coords_3d.append([np.nan, np.nan, np.nan])

    # 2. Collect 3D world positions of body origins (frame positions)
    for b_name in body_names:
        names.append(b_name)
        types.append("body")
        b_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b_name)
        if b_id != -1:
            coords_3d.append(data.xpos[b_id])
        else:
            coords_3d.append([np.nan, np.nan, np.nan])

    # Return empty DataFrame if no objects are specified
    if not coords_3d:
        return pd.DataFrame(columns=["name", "type", "X", "Y"])

    # 3. Project 3D points in a single vectorized call
    pos_array = np.array(coords_3d)
    uv = proj_camera(model, data, cam_id, img_width, img_height, pos_array)

    # 4. Construct DataFrame preserving out-of-bounds coordinates
    return pd.DataFrame(
        {
            "name": names,
            "type": types,
            "X": uv[:, 0],
            "Y": uv[:, 1],
        }
    )

# Util
def calc_local_pos(mj_model: mujoco.MjModel,
                   mj_data: mujoco.MjData,
                   mj_parent_body_name: str,
                   mj_coords: str,
                   marker_pos: np.ndarray,
                   marker_coords: str) -> np.ndarray:
    """
    Calculate the position of a marker in the local frame of a specified parent body.

    :param mj_model: MuJoCo model instance.
    :param mj_data: MuJoCo data instance containing the current simulation state.
    :param mj_parent_body_name: Name of the parent body defined in the MuJoCo model.
    :param mj_coords: coordinate system of mujoco model
    :param parent_pos: Global position [x, y, z] of the reference parent point.
    :param marker_pos: Global position [x, y, z] of the target marker.
    :param smpl_coords: coordinate system of smpl body model
    
    :return: 3D position vector expressed in the parent body's local coordinate frame.
    """
    body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, mj_parent_body_name)
    body_origin = mj_data.xpos[body_id]
    body_world_mat = mj_data.xmat[body_id].reshape(3, 3)
    
    # Align coordiate system
    target_marker_world = reorient_ACS_array(marker_pos, marker_coords, mj_coords)
    
    # Calcualte displacement from the target body
    displacement = target_marker_world - body_origin
    
    # Calcualte local pose
    local_pos = body_world_mat.T @ displacement
    return local_pos

def get_global_pos(mj_model: mujoco.MjModel,
                   mj_data: mujoco.MjData, 
                   target_body: str,
                   local_pos: np.ndarray) -> np.ndarray:
    """
    Transform a local position vector on a body into the global world frame.

    :param mj_model: MuJoCo model instance.
    :param mj_data: MuJoCo data instance containing the current simulation state.
    :param target_body: Name of the reference body in the MuJoCo model.
    :param local_pos: 3D position vector in the target body's local coordinate frame.
    
    :return: 3D position vector in the global world frame.
    """
    body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, target_body)
    body_world_mat = mj_data.xmat[body_id].reshape(3, 3)
    body_origin = mj_data.xpos[body_id]
    
    global_pos = body_origin + (body_world_mat @ local_pos)
    return global_pos

def calc_local_quat(quat_xyzw: np.ndarray,
                    parent_body_name: str,
                    mj_model: mujoco.MjModel,
                    mj_data: mujoco.MjData) -> np.ndarray:
    """
    Compute the orientation of a marker relative to a parent body frame in MuJoCo.

    :param quat_xyzw: World-frame marker orientation quaternion in [x, y, z, w] format.
    :param parent_body_name: Name of the parent body defined in the MuJoCo model.
    :param mj_model: MuJoCo model instance.
    :param mj_data: MuJoCo data instance containing the current simulation state.
    
    :return: Relative rotation quaternion [x, y, z, w] representing the marker relative to the body.
    """
    # Normalize the marker quaternion to ensure valid rotation representation
    quat_marker_world = np.asarray(quat_xyzw, dtype=float)
    quat_marker_world /= np.linalg.norm(quat_marker_world)

    # Query body ID using its name
    body_id = mujoco.mj_name2id(mj_model,
                                mujoco.mjtObj.mjOBJ_BODY,
                                parent_body_name)

    # Convert MuJoCo quaternion order [w, x, y, z] to SciPy order [x, y, z, w]
    body_quat_xyzw = mj_data.xquat[body_id][[1, 2, 3, 0]]

    # Compute relative rotation: R_local = R_body.inv() * R_marker
    r_body = Rotation.from_quat(body_quat_xyzw)
    r_marker = Rotation.from_quat(quat_marker_world)

    r_local = r_body.inv() * r_marker

    return r_local.as_quat()
    
if __name__ == "__main__":
    # Load model
    model_path = "/home/seojin/Tools/biomechanics/musclemimic_models/musclemimic_models/model/body/myofullbody.xml"
    mj_model = mujoco.MjModel.from_xml_path(model_path)
    mj_data = mujoco.MjData(model)
    get_body_pos(mj_model, mj_data)
    get_site_pos(mj_model, mj_data)
    get_all_muscle_paths(mj_model, mj_data)
    