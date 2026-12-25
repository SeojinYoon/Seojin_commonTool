
# Common Libraaries
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ipywidgets import interact, IntSlider
from mpl_toolkits.mplot3d import Axes3D
from typing import (
    Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
)
from df_util import search_column_index, get_column_keywords

# Functions
def dynamic_marker_pos(video_path: str, 
                       dlc_predictions: np.ndarray, 
                       bodyparts: np.ndarray):
    """
    Visualize marker positions on a video frame.

    :param video_path: Path to the video file.
    :param dlc_predictions(shape: (#step, #marker, 2)): predicted body part positions of DeepLabCut
    :param bodyparts(shape: #marker): body part information
    """
    video = cv2.VideoCapture(video_path)
    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    slider = IntSlider(
        min=0,
        max=frame_count - 1,
        step=1,
        layout={'width': '900px'}
    )

    @interact(step_i=slider)
    def func1(step_i):
        fig, axis = plt.subplots(1, 1, figsize=(12, 6))

        video.set(cv2.CAP_PROP_POS_FRAMES, step_i)
        ret, frame = video.read()

        if not ret:
            print(f"Failed to read frame {step_i}.")
            plt.close(fig)
            return

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        axis.imshow(frame)

        colors = ["red", "blue", "green", "orange"]
        for marker_i, bodypart in enumerate(bodyparts):
            x = dlc_predictions[step_i, marker_i, 0]
            y = dlc_predictions[step_i, marker_i, 1]
        
            axis.scatter(x, y, s = 50, color = colors[marker_i], label = bodypart)
            axis.text(x, y, bodypart, fontsize = 10, color = colors[marker_i])
            
        axis.set_title(f"Frame {step_i}")
        plt.show()

def get_dlc(dlc_path: str,
            frame_i: int,
            landmarks: Sequence[str] = ("SU", "SR", "SD", "SL")) -> np.ndarray:
    """
    Extract 2D marker coordinates for specified spheres at a single frame from a DLC file.

    :param dlc_path: Path to the DLC HDF5 file
    :param frame_i: Frame index to read
    :param landmarks: Sequence of landmark column names
    
    :return: Array of 2D marker coordinates with shape (M, 2)
    """
    dlc_xs_df, dlc_ys_df, _ = get_markers_from_data(dlc_path)
    img_marker_pts = [ [ dlc_xs_df.iloc[frame_i][name], dlc_ys_df.iloc[frame_i][name] ]
                       for name in landmarks ]
    return np.array(img_marker_pts, dtype=np.float64)

def get_markers_from_data(dlc_result_path):
    """
    get marker trajectory datas from hdf5
    
    (convert csv data file to dataframe)
    
    :param dlc_result_path:

    ex) /mnt/sdb2/DeepDraw/Projects/20220801_DP02_mri/Camera1/Video_cut/cut_0_cam_1_run_1DLC_resnet50_20220801_DP02_mriAug22shuffle1_60000.h5

    return
        dlc_marker_trajectories: numpy.array(n_time, n_markers, n_coords)
        dlc_marker_likelihoods: numpy.array(n_time, n_markers, 1)
    """
    ''' '''
    
    # Load data
    trajectories_withLikelihood = pd.read_hdf(dlc_result_path)
    scorer = trajectories_withLikelihood.columns[0][0]
    n_time, n_dim = trajectories_withLikelihood.shape

    # Filtering
    likelihood_column_indexes = search_column_index(trajectories_withLikelihood, [scorer, "", "likelihood"])
    x_trj_column_indexes = search_column_index(trajectories_withLikelihood, [scorer, "", "x"])
    y_trj_column_indexes = search_column_index(trajectories_withLikelihood, [scorer, "", "y"])

    # Filtered data
    dlc_xs_df = trajectories_withLikelihood.iloc[:, x_trj_column_indexes]
    dlc_ys_df = trajectories_withLikelihood.iloc[:, y_trj_column_indexes]
    dlc_likelihoods_df = trajectories_withLikelihood.iloc[:, likelihood_column_indexes]
    
    # Rename - columns
    bodyparts = dlc_xs_df.columns.get_level_values(level = "bodyparts")
    dlc_xs_df.columns = bodyparts
    dlc_ys_df.columns = bodyparts
    dlc_likelihoods_df.columns = bodyparts

    dlc_xs_df.insert(0, "Frame_i", np.arange(n_time))
    dlc_ys_df.insert(0, "Frame_i", np.arange(n_time))
    dlc_likelihoods_df.insert(0, "Frame_i", np.arange(n_time))
    
    return dlc_xs_df, dlc_ys_df, dlc_likelihoods_df
    