import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
import os

def filter_df_on_likelihood(df: pd.DataFrame, threshold: float = 0.98, interpolate_between: bool = True) -> pd.DataFrame:
    '''
    Filters a dataframe on likelihood values, with optional interpolation between valid points.
    df: dataframe with columns (x, y, likelihood) and a multiindex with levels (bodypart, coordinate)
    threshold: likelihood threshold for filtering
    interpolate_between: whether to interpolate between valid points (if False, will just drop low-likelihood points)
    Returns a dataframe with columns (x, y) and the same index as the input dataframe, but with low-likelihood points filtered out or interpolated.
    '''
    df = df.copy()
    df.columns = df.columns.droplevel((0,1))
    if not interpolate_between:
        df = df[df["likelihood"] >= threshold]
    else:
        df.loc[df["likelihood"] < threshold] = pd.NA
        if df.iloc[0].isna().all():
            first_vals = df.isna().values.argmin(axis=0)
            for i, val in enumerate(first_vals):
                df.iloc[[0, i]] = df.iloc[[val, i]].copy()
        if df.iloc[-1].isna().all():
            last_vals = len(df) - df.isna().values[::-1].argmin(axis=0) - 1
            for i, val in enumerate(last_vals):
                df.iloc[[-1, i]] = df.iloc[[val, i]].copy()
        df.interpolate(inplace=True)
    return df[["x", "y"]]

def get_camera_sync_times(keypoint_df: pd.DataFrame, sync_df: pd.DataFrame, fps: int = 60) -> pd.DataFrame:
    """
    Gets camera times corresponding to ephys times using synchronization data.
    keypoint_df: dataframe with multiindex (bodypart, coordinate) and a datetime index representing keypoint tracking data
    sync_df: dataframe with columns "FirstPoke_EphysTime" and "backcam_aligned_P1In_times" representing synchronization times between ephys and camera
    fps: frames per second of the camera data
    Returns a dataframe with columns "ephys_time" and "camera_time" representing the corresponding ephys and camera times for each keypoint frame.
    """
    first_pokes = sync_df["FirstPoke_EphysTime"].values
    mask = ~np.isnan(first_pokes)
    ephys_times = first_pokes[mask]
    camera_times = sync_df["backcam_aligned_P1In_times"].values[mask]
    camera_frames = np.round(camera_times * fps)
    frame_to_ephys_interpolation = interp1d(camera_frames,ephys_times,fill_value='extrapolate')
    frame_to_camera_interpolation = interp1d(camera_frames,camera_times,fill_value='extrapolate')
    camera_frames_from_movement = keypoint_df.iloc[:,0].index.values
    camera_frames_in_ephys_time = frame_to_ephys_interpolation(camera_frames_from_movement)
    camera_frames_in_camera_time = frame_to_camera_interpolation(camera_frames_from_movement)
    return pd.DataFrame({
        "ephys_time": camera_frames_in_ephys_time,
        "camera_time": camera_frames_in_camera_time
    })

def calculate_average_keypoint(df: pd.DataFrame, keypoint_cols: list[str] = ["left_ear", "right_ear", "head_centre"], threshold: list[float] = [0.98, 0.98, 0.98]) -> pd.DataFrame:
    """
    Calculates an average keypoint location from multiple keypoints, filtering on likelihood and optionally interpolating between valid points.
    df: dataframe with columns (x, y, likelihood) and a multiindex with levels (bodypart, coordinate)
    keypoint_cols: list of bodypart names to include in the average calculation
    threshold: likelihood threshold(s) for filtering keypoints; can be a single float applied to all keypoints or a list of floats for each keypoint
    Returns a dataframe with columns (x, y) representing the average keypoint location at each time point.
    """
    if isinstance(threshold, float):
        threshold = [threshold] * len(keypoint_cols)
    output = None
    for keypoint_col, thresh in zip(keypoint_cols, threshold):
        keypoint_data = df.loc[:, (slice(None), keypoint_col, ["x", "y", "likelihood"])]
        keypoint_data = filter_df_on_likelihood(keypoint_data, thresh)
        if output is None:
            output = keypoint_data
            counts = pd.DataFrame(np.ones(len(output)), index=output.index)
            counts = pd.concat([counts.T] * 2).T
            counts.columns = ("x", "y")
        else:
            new_idxs = keypoint_data[~keypoint_data.index.isin(output.index)].index
            new_counts = pd.DataFrame(np.ones(len(new_idxs)), index=new_idxs)
            new_counts = pd.concat([new_counts.T] * 2).T
            new_counts.columns = ("x", "y")
            shared_idxs = keypoint_data[keypoint_data.index.isin(output.index)].index
            counts = pd.concat([counts, new_counts]).sort_index()
            keypoint_data.loc[shared_idxs] /= counts.loc[shared_idxs]
            output.loc[shared_idxs] *= (counts.loc[shared_idxs] - 1) / counts.loc[shared_idxs]
            output.loc[shared_idxs] += keypoint_data.loc[shared_idxs]
            output = pd.concat([keypoint_data.loc[new_idxs], output]).sort_index()
    return output