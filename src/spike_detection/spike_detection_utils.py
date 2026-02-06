import scipy.signal as signal
import numpy as np
from scipy.spatial import cKDTree
from collections import defaultdict, deque
from ibldsp.voltage import destripe

def channel_covariance(x: np.ndarray, center: bool = True) -> np.ndarray:
    """
    Computes channel covariance matrix.
    x: (T x C) time x channels
    center: whether to center channels by mean
    Returns (C x C) covariance matrix.
    """
    if center:
        x = x - np.mean(x, axis=0, keepdims=True)
    n_samples = x.shape[0]
    return (x.T @ x) / (n_samples - 1)


def whiten_channels(x: np.ndarray, cov: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """
    Whitens channels.
    x: (T x C) time x channels
    cov: (C x C) covariance matrix
    Returns whitened x of same shape.
    """
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_sqrt = 1.0 / np.sqrt(eigvals + eps)
    W = eigvecs @ np.diag(inv_sqrt) @ eigvecs.T
    return x @ W

def scale_channels_mad(x: np.ndarray, scale: float = 1.4826, eps: float = 1e-10) -> np.ndarray:
    """
    Scales each channel by its median absolute deviation (MAD).
    x: (T x C) time x channels
    Returns scaled x of same shape.
    1.4826 scales MAD to be consistent with std for Gaussian data.
    """
    med = np.median(x, axis=0, keepdims=True)
    mad = np.median(np.abs(x - med), axis=0, keepdims=True) + eps
    return (x - med) / (scale * mad)


def build_neighbors(geometry: np.ndarray, radius: float = None, k_nearest: int = None, include_self: bool = False) -> list[np.ndarray]:
    """
    Constructs spatial neighbors for each channel.
    geometry: (C x D) array (e.g., x,y in spatial units)
    radius: float, spatial radius for neighbors
    k_nearest: int, number of nearest neighbors
    Returns: list of neighbor index arrays for each channel, length C
    Radius and k_nearest are mutually exclusive; one must be specified.
    """
    if radius is None and k_nearest is None:
        raise ValueError("Either radius or k_nearest must be specified.")
    if radius is not None and k_nearest is not None:
        raise ValueError("Only one of radius or k_nearest can be specified.")
    tree = cKDTree(geometry)
    if k_nearest is not None:
        neigh = tree.query(geometry, k=k_nearest)[1]
    else:
        neigh = tree.query_ball_point(geometry, r=radius)
    neighbors = []
    for i, idx in enumerate(neigh):
        idx = np.asarray(idx, dtype=int)
        if not include_self:
            idx = idx[idx != i]  # remove self
        neighbors.append(idx)
    return neighbors


def local_median_car(x: np.ndarray, neighbors: list[np.ndarray]) -> np.ndarray:
    """
    x: (T x C) time x channels
    neighbors: list of neighbor index arrays, length C
    Returns x with local median common average reference applied.
    """
    x_csr = x.copy()
    for ch, nb in enumerate(neighbors):
        if nb.size == 0:
            continue
        local_median = np.median(x[:, nb], axis=1)
        x_csr[:, ch] = x[:, ch] - local_median
    return x_csr


def bandpass_filter(x: np.ndarray, order: int = 3, lowcut: float = 300, highcut: float = 6000, fs: float = 30000) -> np.ndarray:
    """
    x: (T x C) time x channels
    0 < lowcut < highcut < fs/2
    0 < order
    Returns filtered x of same shape.
    """
    b, a = signal.butter(order, [lowcut, highcut], "bandpass", fs=fs)
    return signal.filtfilt(b, a, x, axis=1)



def detect_negative_peaks(x: np.ndarray, fs: float, threshold: float, refractory_period: float = 0.001) -> list[tuple[int, int, float]]:
    """
    Detects negative peaks in each channel.
    x: (T x C) time x channels
    fs: sampling frequency in Hz
    threshold: negative value (e.g. -5 if z-scored, or -50 uV etc)
    refractory_period: minimum time between peaks in seconds
    Returns list of (sample_index, channel, value)
    """
    T, C = x.shape
    refractory_samp = int(round(refractory_period * fs))
    events = []
    for ch in range(C):
        peaks, props = signal.find_peaks(-x[:, ch], height=threshold, distance=refractory_samp)
        vals = -props["peak_heights"]
        events.extend([(int(p), ch, float(v)) for p, v in zip(peaks, vals)])
    return events


def consolidate_events(peaks: list[tuple[int, int, float]], fs: float, neighbors: list[np.ndarray], temporal_window: float = 0.0003, min_channels: int = 3) -> list[tuple[int, int, float]]:
    """
    peaks: list of (sample, ch, value) where value is negative at spike trough
    fs: sampling frequency in Hz
    neighbors: list of arrays per channel (spatial neighbors)
    temporal_window: time window in seconds for grouping peaks
    min_channels: minimum number of channels in a cluster to accept event
    Returns list of consolidated (sample, ch, value) events
    """
    by_ch = defaultdict(list)
    for s, ch, v in peaks:
        by_ch[ch].append((s, v))
    for ch in by_ch:
        by_ch[ch].sort()

    peak_id = {(s, ch): v for (s, ch, v) in peaks}
    visited = set()

    tw = int(round(temporal_window * fs))

    consolidated = []
    for (s0, ch0, _) in peaks:
        key0 = (s0, ch0)
        if key0 in visited:
            continue

        q = deque([key0])
        cluster = []

        visited.add(key0)

        while q:
            s, ch = q.popleft()
            v = peak_id[(s, ch)]
            cluster.append((s, ch, v))

            candidate_channels = np.concatenate(([ch], neighbors[ch])) if len(neighbors[ch]) else np.array([ch])
            for c2 in candidate_channels:
                lst = by_ch.get(int(c2), [])
                if not lst:
                    continue
                for s2, v2 in lst:
                    if s2 < s - tw:
                        continue
                    if s2 > s + tw:
                        break
                    k2 = (s2, int(c2))
                    if k2 in peak_id and k2 not in visited:
                        visited.add(k2)
                        q.append(k2)

        ch_set = {ch for _, ch, _ in cluster}
        if len(ch_set) < min_channels:
            continue

        s_hat, ch_hat, v_hat = min(cluster, key=lambda t: t[2])

        consolidated.append((int(s_hat), int(ch_hat), float(v_hat)))

    return consolidated

def process_destripe(x: np.ndarray, fs: float, geometry: np.ndarray) -> np.ndarray:
    """
    Performs IBL destripe method
    x: (T x C) array of raw data
    fs: sampling frequency in Hz
    geometry: (C x D) array of channel spatial locations
    Returns destriped data of same shape as x
    """
    return destripe(x, fs, geometry)

def mark_events(x: np.ndarray, events: list[tuple[int, int, float]], neighbors: list[np.ndarray]) -> list[list[tuple[int, int, float]]]:
    """
    Marks events with neighboring channel values.
    x: (T x C) array
    events: list of (sample, channel, value) tuples
    neighbors: list of arrays per channel (spatial neighbors)
    Returns marks: list of lists of (sample, channel, value) tuples for each event
    """
    marks = []
    for event in events:
        s, ch, _ = event
        spatial_neighbors = neighbors[ch]
        marks.append([
            (s, nch, x[s, nch]) for nch in spatial_neighbors
        ])
    return marks

def spatial_localization(marks: list[list[tuple[int, int, float]]], geometry: np.ndarray) -> list[dict]:
    """
    Spatially localizes events using weighted average of marks.
    events: list of list of (sample, channel, value) tuples
    geometry: (C x D) array (e.g., x,y in spatial units)
    Returns locations associated with each event in the input list.
    """
    locs = []
    for mark in marks:
        if not mark:
            locs.append(None)
            continue
        positions = []
        weights = []
        for s, ch, v in mark:
            positions.append(geometry[ch])
            weights.append(-v)
        positions = np.array(positions)
        weights = np.array(weights)
        weights /= np.sum(weights)
        loc = np.sum(positions * weights[:, np.newaxis], axis=0)
        locs.append(loc)
    return locs
