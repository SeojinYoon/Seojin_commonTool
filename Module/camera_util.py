
# Common Libraries
import cv2
import numpy as np
from tqdm import tqdm
from typing import List, Sequence, Tuple, Union, Dict
from scipy.optimize import minimize_scalar

# Functions
def render_skin_on2D(body_model,
                     renderer,
                     smpl_pose,
                     smpl_body_shape,
                     smpl_Rh,
                     smpl_Th,
                     camera_img,
                     camera_K,
                     camera_dist,
                     camera_R,
                     camera_T):
    """
    Render SMPL skin mesh on a 2D camera image.

    :param body_model: smpl body model
    :param renderer: renderer of easymocap
    :param smpl_pose: SMPL pose parameters (shape: #pos)
    :param smpl_body_shape: SMPL body shape parameters (shape: #body param).
    :param smpl_Rh: SMPL global rotation parameters (shape: xyz).
    :param smpl_Th: SMPL global translation parameters (shape: xyz).
    :param camera_img: Original camera image (height, width, 3).
    :param camera_K: Camera intrinsic matrix (shape: 3x3).
    :param camera_dist: Camera distortion coefficients (shape: 5x1).
    :param camera_R: Camera rotation matrix (shape: 3x3).
    :param camera_T: Camera translation vector (shape 3x1).
    
    :return: Rendered image with the SMPL mesh overlaid.
    """
    # Undistortion
    img = cv2.undistort(camera_img, camera_K, camera_dist, None)

    # Mesh
    smpl_param = {
        "poses": np.expand_dims(smpl_pose, 0),
        "shapes": np.expand_dims(smpl_body_shape, 0),
        "Rh": np.expand_dims(smpl_Rh, 0),
        "Th": np.expand_dims(smpl_Th, 0),
    }

    vertices = body_model(return_verts=True, 
                          return_tensor=False,
                          **smpl_param)[0]

    render_data = {
        0: {
            "vertices": vertices,
            "faces": body_model.faces,
            "vid": 0,
            "name": "body",
        }
    }

    camera_info = {
        "K": camera_K[None, :, :],
        "R": camera_R[None, :, :],
        "T": camera_T[None, :, :],
    }

    rendered = renderer.render(render_data,
                               camera_info,
                               [img],
                               add_back=True)[0]

    rendered = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)
    return rendered

def render_skin_video(body_model,
                      renderer,
                      pose_df,
                      pose_all,
                      shape_all,
                      Rh_all,
                      Gt_all,
                      video_path,
                      camera_K,
                      camera_dist,
                      camera_R,
                      camera_T,
                      frame_indices=None,
                      output_path="smpl_render.mp4",
                      fps=30):
    """
    Render SMPL skin meshes on camera frames and save them as a video.

    :param body_model: SMPL body model.
    :param renderer: Renderer of EasyMocap.
    :param pose_df: DataFrame containing the corresponding original video frame IDs.
    :param pose_all: SMPL pose parameters for all frames.
    :param shape_all: SMPL body shape parameters for all frames.
    :param Rh_all: SMPL global rotation parameters for all frames.
    :param Gt_all: SMPL global translation parameters for all frames.
    :param video_path: Path to the original camera video.
    :param camera_K: Camera intrinsic matrix (shape: 3x3).
    :param camera_dist: Camera distortion coefficients.
    :param camera_R: Camera rotation matrix (shape: 3x3).
    :param camera_T: Camera translation vector (shape: 3x1).
    :param frame_indices: Data indices to render. If None, render all available frames.
    :param output_path: Path for the output MP4 video.
    :param fps: Frames per second of the output video.
    :return: Output video path.
    """

    cap = cv2.VideoCapture(video_path)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_indices is None:
        frame_indices = np.arange(n_frames)
    else:
        frame_indices = np.asarray(frame_indices)
        
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    pose_frame_idx = pose_df[("3D", ".", "Frame_i")].values
    frame_to_pose_i = { int(frame_id): pose_i for pose_i, frame_id in enumerate(pose_frame_idx) }
    
    writer = None
    try:
        for i in tqdm(frame_indices, desc="Rendering", unit="frame"):
            i = int(i)
    
            # Load camera image
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, camera_img = cap.read()
    
            if not ret:
                print(f"Failed to read frame {i}")
                continue
    
            # Find corresponding SMPL pose
            pose_i = frame_to_pose_i.get(i)
    
            if pose_i is None:
                # No SMPL data -> keep original frame
                rendered_bgr = cv2.undistort(
                    camera_img,
                    camera_K,
                    camera_dist,
                    None
                )
    
            else:
                # Render SMPL
                rendered = render_skin_on2D(
                    body_model=body_model,
                    renderer=renderer,
                    smpl_pose=pose_all[pose_i],
                    smpl_body_shape=shape_all[pose_i],
                    smpl_Rh=Rh_all[pose_i],
                    smpl_Th=Gt_all[pose_i],
                    camera_img=camera_img,
                    camera_K=camera_K,
                    camera_dist=camera_dist,
                    camera_R=camera_R,
                    camera_T=camera_T,
                )
    
                rendered_bgr = cv2.cvtColor(
                    rendered,
                    cv2.COLOR_RGB2BGR
                )
    
            # Initialize writer
            if writer is None:
                height, width = rendered_bgr.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    
                writer = cv2.VideoWriter(
                    output_path,
                    fourcc,
                    fps,
                    (width, height)
                )
    
                if not writer.isOpened():
                    raise RuntimeError(
                        f"Could not create video: {output_path}"
                    )
    
            writer.write(rendered_bgr)
    
    finally:
        cap.release()
    
        if writer is not None:
            writer.release()

    return output_path

def estimate_intrinsics(obj_pts: np.ndarray,
                        img_pts: np.ndarray,
                        img_height: int,
                        img_width: int,
                        bounds: Tuple[float, float] = (600, 1800),
                        par: float = 1.0) -> np.ndarray:
    """
    Estimate cam focal length fx (with fy = fx * par) from a single planar view.

    :param obj_pts: 3D planar object coordinates of shape (N, 3) in meters
    :param img_pts: 2D image coordinates of shape (N, 2) in pixels
    :param img_height: Image height in pixels
    :param img_width: Image width in pixels
    :param bounds: Search bounds (min_fx, max_fx) in pixels
    :param par: Pixel aspect ratio (px / py = fy / fx)
    :return: Estimated 3x3 intrinsic cam matrix K
    """
    cx, cy = img_width / 2.0, img_height / 2.0
    obj_pts_3d = np.ascontiguousarray(obj_pts, dtype=np.float64).reshape(-1, 3)
    img_pts_2d = np.ascontiguousarray(img_pts, dtype=np.float64).reshape(-1, 2)

    def reproj_loss(f_cur: float) -> float:
        K_cur = np.array([ [ f_cur, 0.0,         cx  ],
                           [ 0.0,   f_cur * par, cy  ],
                           [ 0.0,   0.0,         1.0 ] ], dtype=np.float64)
        ret, r_tmp, t_tmp = cv2.solvePnP(obj_pts_3d, img_pts_2d, K_cur, None, flags=cv2.SOLVEPNP_IPPE)
        if not ret:
            return 1e6
        proj, _ = cv2.projectPoints(obj_pts_3d, r_tmp, t_tmp, K_cur, None)
        return float(np.mean(np.linalg.norm(img_pts_2d - proj.reshape(-1, 2), axis=1)))

    res = minimize_scalar(reproj_loss, bounds=bounds, method="bounded")
    f_est = float(res.x)

    K = np.array([ [ f_est, 0.0,         cx  ],
                   [ 0.0,   f_est * par, cy  ],
                   [ 0.0,   0.0,         1.0 ] ], dtype=np.float64)

    print(f"Estimated focal length fx: {f_est:.2f} px, fy: {f_est * par:.2f} px (PAR: {par:.4f}, Final reprojection error: {res.fun:.3f} px)")
    return K

def estimate_intrinsics_multiframe(obj_points_list: Sequence[np.ndarray],
                                   img_points_list: Sequence[np.ndarray],
                                   img_height: int,
                                   img_width: int,
                                   bounds: Tuple[float, float] = (600, 1800),
                                   par: float = 1.0,
                                   return_error: bool = False,
                                   verbose: bool = True) -> Union[np.ndarray, Tuple[np.ndarray, float]]:
    """
    Estimate optimal focal length fx (with fy = fx * par) across multiple views.

    :param obj_points_list: List of 3D object point arrays per view
    :param img_points_list: List of corresponding 2D image point arrays per view
    :param img_height: Image height in pixels
    :param img_width: Image width in pixels
    :param bounds: Lower and upper search bounds for fx in pixels
    :param par: Pixel aspect ratio (px / py = fy / fx)
    :param return_error: If True, return (K, mean_reproj_error)
    :param verbose: If True, print opt summary
    :return: Estimated 3x3 intrinsic matrix K (or (K, error) when return_error is True)
    :raises ValueError: If obj_points_list is empty
    """
    cx, cy = img_width / 2.0, img_height / 2.0
    num_views = len(obj_points_list)
    if num_views == 0:
        raise ValueError("No valid frame data provided.")

    formatted_views = [ (np.ascontiguousarray(obj_p, dtype=np.float64).reshape(-1, 3),
                         np.ascontiguousarray(img_p, dtype=np.float64).reshape(-1, 2))
                        for obj_p, img_p in zip(obj_points_list, img_points_list) ]

    def total_reproj_loss(f_cur: float) -> float:
        K_cur = np.array([ [ f_cur, 0.0,         cx  ],
                           [ 0.0,   f_cur * par, cy  ],
                           [ 0.0,   0.0,         1.0 ] ], dtype=np.float64)
        errors = []
        for obj_3d, img_2d in formatted_views:
            ret, r_tmp, t_tmp = cv2.solvePnP(obj_3d, img_2d, K_cur, None, flags=cv2.SOLVEPNP_IPPE)
            if not ret:
                errors.append(100.0)
                continue
            proj, _ = cv2.projectPoints(obj_3d, r_tmp, t_tmp, K_cur, None)
            errors.append(float(np.mean(np.linalg.norm(img_2d - proj.reshape(-1, 2), axis=1))))
        return float(np.mean(errors))

    if abs(bounds[1] - bounds[0]) < 1e-6:
        f_est = float(bounds[0])
        best_err = total_reproj_loss(f_est)
    else:
        res = minimize_scalar(total_reproj_loss, bounds=bounds, method="bounded")
        f_est = float(res.x)
        best_err = float(res.fun)

    K = np.array([ [ f_est, 0.0,         cx  ],
                   [ 0.0,   f_est * par, cy  ],
                   [ 0.0,   0.0,         1.0 ] ], dtype=np.float64)

    if verbose:
        print(f"[{num_views} views opt] Estimated fx: {f_est:.2f} px, fy: {f_est * par:.2f} px (PAR: {par:.4f}, Mean Reproj Error: {best_err:.3f} px)")
    return (K, best_err) if return_error else K

def calc_focal_length(sensor_width: float,
                      sensor_height: float,
                      img_width: int,
                      img_height: int,
                      f_est: float) -> Dict[str, float]:
    """
    Derive hardware-consistent fx, fy, and horizontal/vertical FOV from sensor dimensions.

    :param sensor_width: Physical sensor width in mm
    :param sensor_height: Physical sensor height in mm
    :param img_width: Image width in pixels
    :param img_height: Image height in pixels
    :param f_est: Estimated horizontal focal length fx in pixels
    :return: Dictionary containing fx, fy, fov_x, and fov_y
    """
    px = sensor_width / img_width
    py = sensor_height / img_height
    par = px / py

    fx_init = f_est
    fy_init = f_est * par

    fov_x = float(2.0 * np.arctan(img_width / (2.0 * fx_init)) * (180.0 / np.pi))
    fov_y = float(2.0 * np.arctan(img_height / (2.0 * fy_init)) * (180.0 / np.pi))

    print(f"Hardware-derived Initial Intrinsics: fx={fx_init:.2f}px, fy={fy_init:.2f}px (Sensor PAR: {par:.4f})")
    print(f"H-FOV: {fov_x:.2f}°, V-FOV: {fov_y:.2f}°")
    return { "fx" : fx_init,
             "fov_x" : fov_x,
             "fy" : fy_init,
             "fov_y" : fov_y }

