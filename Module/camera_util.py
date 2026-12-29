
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

def calc_focal_length(sensor_size: Tuple[float, float],
                      img_resolution: Tuple[int, int],
                      f_est: float) -> Dict[str, float]:
    """
    Derive hardware-consistent fx, fy, and horizontal/vertical FOV from sensor dimensions.

    :param sensor_size: Physical sensor width and height in mm as (width, height).
    :param img_resolution: Image resolution in pixels as (width, height).
    :param f_est: Estimated horizontal focal length fx in pixels.
    
    :return: Dictionary containing fx, fy, fov_x, and fov_y.
    """
    sensor_width, sensor_height = sensor_size
    img_width, img_height = img_resolution

    px = sensor_width / img_width
    py = sensor_height / img_height
    par = px / py

    fx = float(f_est)
    fy = fx * par

    fov_x = float(np.degrees(2.0 * np.arctan(img_width / (2.0 * fx))))
    fov_y = float(np.degrees(2.0 * np.arctan(img_height / (2.0 * fy))))

    return {
        "fx": fx,
        "fy": fy,
        "fov_x": fov_x,
        "fov_y": fov_y,
    }

class IntrinsicEstimator:
    """
    Estimate optimal camera focal length fx (with fy = fx * par) across multiple views
    by minimizing the mean 2D reprojection error via bounded scalar optimization.
    """
    
    INVALID_LOSS = 1e9

    def __init__(self,
                 img_resolution: Tuple[int, int],
                 bounds: Tuple[float, float] = (600.0, 1800.0),
                 par: float = 1.0,
                 pnp_flag: int = cv2.SOLVEPNP_IPPE):
        """
        :param img_resolution: Image resolution in pixels as (width, height).
        :param bounds: Lower and upper search bounds for focal length fx in pixels.
        :param par: Pixel aspect ratio (fy / fx). Defaults to 1.0 (square pixels).
        :param pnp_flag: OpenCV solvePnP algorithm flag. Defaults to cv2.SOLVEPNP_IPPE (for planar 3D points).
        """
        img_width, img_height = img_resolution
        self.cx = img_width / 2.0
        self.cy = img_height / 2.0
        self.bounds = bounds
        self.par = par
        self.pnp_flag = pnp_flag

    def _build_K(self, fx: float) -> np.ndarray:
        """
        Construct the 3x3 camera intrinsic matrix K for a given focal length fx.

        :param fx: Focal length along the x-axis in pixels.
        
        :return: 3x3 camera intrinsic matrix K (dtype: float64).
        """
        return np.array(
            [[fx,  0.0,           self.cx],
             [0.0, fx * self.par, self.cy],
             [0.0, 0.0,           1.0]],
            dtype=np.float64,
        )

    def _prepare_views(self,
                       pose_3Ds: Sequence[np.ndarray],
                       pose_2Ds: Sequence[np.ndarray]) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Convert per-view 3D/2D point arrays into contiguous float64 arrays compatible with OpenCV.

        :param pose_3Ds: Sequence of 3D point arrays per view, shape: (#frames, #spheres, 3).
        :param pose_2Ds: Sequence of 2D point arrays per view, shape: (#frames, #spheres, 2).
        
        :return: List of (obj_3d, obj_2d) tuples reshaped to (#frames * #spheres, 3) and (#frames * #spheres, 2).
        """
        return [
            (
                np.ascontiguousarray(obj_p, dtype=np.float64).reshape(-1, 3),
                np.ascontiguousarray(img_p, dtype=np.float64).reshape(-1, 2),
            )
            for obj_p, img_p in zip(pose_3Ds, pose_2Ds)
        ]

    def _reproj_error(self,
                      view: Tuple[np.ndarray, np.ndarray],
                      K: np.ndarray) -> Union[float, None]:
        """
        Compute mean 2D reprojection error (in pixels) for a single view.

        :param view: Tuple of (obj_3d, obj_2d) arrays with shapes (N, 3) and (N, 2).
        :param K: 3x3 camera intrinsic matrix to evaluate.
        
        :return: Mean Euclidean reprojection error in pixels, or None if solvePnP fails.
        """
        obj_3d, obj_2d = view
        ok, rvec, tvec = cv2.solvePnP(obj_3d, obj_2d, K, None, flags=self.pnp_flag)
        if not ok:
            return None

        proj, _ = cv2.projectPoints(obj_3d, rvec, tvec, K, None)  # shape: (#frames * #spheres, 1, 2)
        proj_2d = proj.reshape(-1, 2)  # shape: (#frames * #spheres, 2)
        pixel_errors = np.linalg.norm(obj_2d - proj_2d, axis=1)  # reprojection error, shape: (#frames * #spheres,)
        return float(np.mean(pixel_errors))

    def _reproj_errors(self,
                       f_cur: float,
                       views: Sequence[Tuple[np.ndarray, np.ndarray]]) -> float:
        """
        Objective function computing the mean reprojection error across all views for a candidate fx.

        :param f_cur: Candidate focal length fx in pixels.
        :param views: Preprocessed sequence of (obj_3d, obj_2d) tuples.
        
        :return: Mean reprojection error across all views in pixels, or INVALID_LOSS if any view fails.
        """
        K_cur = self._build_K(f_cur)
        errors = []

        for view in views:
            err = self._reproj_error(view, K_cur)
            if err is None:
                return self.INVALID_LOSS
            errors.append(err)

        return float(np.mean(errors))

    def estimate(self,
                 pose_3Ds: Sequence[np.ndarray],
                 pose_2Ds: Sequence[np.ndarray]) -> Tuple[np.ndarray, float]:
        """
        Estimate the optimal intrinsic matrix K and corresponding mean reprojection error.

        :param pose_3Ds: Sequence of 3D object point arrays per view, shape: (#frames, #spheres, 3).
        :param pose_2Ds: Sequence of 2D image point arrays per view, shape: (#frames, #spheres, 2).
        
        :return: Tuple of (estimated 3x3 intrinsic matrix K, mean reprojection error in pixels).
        """
        if len(pose_3Ds) == 0 or len(pose_3Ds) != len(pose_2Ds):
            raise ValueError("pose_3Ds and pose_2Ds must be non-empty and have the same length.")

        views = self._prepare_views(pose_3Ds, pose_2Ds)

        res = minimize_scalar(lambda f: self._reproj_errors(f, views),
                              bounds = self.bounds,
                              method = "bounded")
        f_est = float(res.x) # focal length
        best_err = float(res.fun)

        K = self._build_K(f_est)
        print(
            f"[{len(views)} views opt] Estimated fx: {f_est:.2f} px, fy: {f_est * self.par:.2f} px "
            f"(PAR: {self.par:.4f}, Mean Reproj Error: {best_err:.3f} px)"
        )
        return K, best_err
        