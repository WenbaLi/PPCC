import argparse
import shutil
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from utils.config import cfg_from_yaml_file

SUPPORTED_EXTENSIONS = {".obj", ".txt", ".npy"}
KNN_POINT_NUM = 10
IOU_THRESHOLD = 0.5
EVAL_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_CHUNK_SIZE = 8192
POINT_COUNT_GROUPS = ("4096", "8192", "16384", "all")


def parse_sample_filename(filename):
    """Parse category id, object name, point count, and part ids from a sample filename."""
    stem = Path(filename).stem
    fields = stem.split("_")
    if len(fields) < 4:
        raise ValueError(f"Invalid sample filename: {filename}")

    category_id = fields[0]
    object_name = fields[1]
    point_count = fields[2]
    part_ids = fields[3:]
    return category_id, object_name, point_count, part_ids

################################################
# Compute the Chamfer distance and point-count accuracy.
def mean_nearest_neighbor_distance(source_points, target_points, squared=True):
    """
    For every point in source_points, find the nearest point in target_points
    and return the mean nearest-neighbor distance.
    """
    source_points = np.asarray(source_points, dtype=np.float64)
    target_points = np.asarray(target_points, dtype=np.float64)

    if source_points.ndim != 2 or source_points.shape[1] < 3:
        raise ValueError("source_points must have shape (N, 3) or more columns")
    if target_points.ndim != 2 or target_points.shape[1] < 3:
        raise ValueError("target_points must have shape (M, 3) or more columns")
    if len(source_points) == 0 or len(target_points) == 0:
        raise ValueError("point clouds cannot be empty")

    tree = cKDTree(target_points[:, :3])
    distances, _ = tree.query(source_points[:, :3], k=1)
    if squared:
        distances = distances ** 2
    return float(np.mean(distances))


def chamfer_distance(complete_obj, pred_obj, squared=True):
    """
    Calculate the bidirectional Chamfer distance between complete and pred points.

    Returns a dict:
        complete_to_pred: mean nearest-neighbor distance from complete to pred
        pred_to_complete: mean nearest-neighbor distance from pred to complete
        chamfer: (complete_to_pred + pred_to_complete) / 2
        chamfer_sum: complete_to_pred + pred_to_complete
    """
    complete_points = np.asarray(complete_obj)
    pred_points = np.asarray(pred_obj)

    complete_to_pred = mean_nearest_neighbor_distance(complete_points, pred_points, squared=squared)
    pred_to_complete = mean_nearest_neighbor_distance(pred_points, complete_points, squared=squared)

    return {
        "complete_to_pred": complete_to_pred,
        "pred_to_complete": pred_to_complete,
        "chamfer": (complete_to_pred + pred_to_complete) / 2,
    }


def target_point_count_from_complete_name(complete_file):
    """
    Parse the target point count from the complete .npy filename.

    Example:
        02958343_14ab7a48f51bfe69597505fd7d99b613_16384_8_9_10_11.npy
        split("_")[2] -> 16384
    """
    complete_file = Path(complete_file)
    parts = complete_file.stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"complete filename has no target count field: {complete_file.name}")
    return int(parts[2])


def is_pred_point_count_correct(pred_obj, complete_file):
    """Check whether pred point count matches the point count in complete filename."""
    return len(pred_obj) == target_point_count_from_complete_name(complete_file)


#######################
# Select the complete sample with the most part labels for each object.

def get_largest_part_samples(complete_dir, extensions=SUPPORTED_EXTENSIONS):
    """
    For each object in complete_dir, return the filename with the most part ids.

    Files are grouped by (category_id, object_name). If several files have the
    same max part count, the lexicographically smaller filename is kept.
    """
    complete_dir = Path(complete_dir)
    extensions = {ext.lower() for ext in extensions}
    best_samples = {}

    for file_path in complete_dir.iterdir():
        if not file_path.is_file() or file_path.suffix.lower() not in extensions:
            continue

        category_id, object_name, _, part_ids = parse_sample_filename(file_path.name)
        key = (category_id, object_name)
        part_count = len(part_ids)

        current = best_samples.get(key)
        if current is None or part_count > current[0]:
            best_samples[key] = (part_count, file_path.name)
        elif part_count == current[0] and file_path.name < current[1]:
            best_samples[key] = (part_count, file_path.name)

    return [filename for _, filename in sorted(best_samples.values(), key=lambda item: item[1])]


def save_selected_files(file_names, output_dir, source_dir):
    """Copy selected files from source_dir to output_dir and return saved paths."""
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for file_name in file_names:
        src = source_dir / file_name
        dst = output_dir / file_name
        if not src.is_file():
            raise FileNotFoundError(f"File not found: {src}")
        shutil.copy2(src, dst)
        saved_paths.append(dst)

    return saved_paths

###############################################
# Assign each predicted point the label of its nearest point in the complete cloud.

def build_complete_sample_map(complete_file_names):
    """Build object_name -> complete filename map from selected complete files."""
    sample_map = {}
    for file_name in complete_file_names:
        _, object_name, _, _ = parse_sample_filename(file_name)
        sample_map[object_name] = file_name
    return sample_map


def load_point_cloud(file_path):
    """
    Load obj/txt/npy point cloud data.

    Expected columns are x, y, z, and optional label columns. For obj files,
    only vertex lines starting with 'v ' are read.
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    if suffix == ".npy":
        data = np.load(file_path, allow_pickle=True)
        return np.atleast_2d(np.asarray(data))

    if suffix == ".txt":
        return np.atleast_2d(np.loadtxt(file_path))

    if suffix == ".obj":
        rows = []
        with file_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("v "):
                    continue
                fields = line.split()[1:]
                rows.append([float(value) for value in fields])
        return np.atleast_2d(np.asarray(rows, dtype=np.float32))

    raise ValueError(f"Unsupported file format: {file_path}")


def assign_nearest_complete_labels(pred_obj, complete_obj, chunk_size=GPU_CHUNK_SIZE):
    """
    Assign each pred point the label of its nearest complete point.

    complete_obj must contain at least 4 columns: x, y, z, label.
    Returned data is pred xyz plus assigned label.
    """
    pred_obj = np.asarray(pred_obj)
    complete_obj = np.asarray(complete_obj)

    if pred_obj.ndim != 2 or pred_obj.shape[1] < 3:
        raise ValueError("pred_obj must have at least 3 columns: x, y, z")
    if complete_obj.ndim != 2 or complete_obj.shape[1] < 4:
        raise ValueError("complete_obj must have at least 4 columns: x, y, z, label")

    pred_xyz = pred_obj[:, :3].astype(np.float32, copy=False)
    complete_xyz = complete_obj[:, :3].astype(np.float32, copy=False)
    complete_labels = complete_obj[:, -1]

    if EVAL_DEVICE.type == "cuda":
        try:
            return assign_nearest_complete_labels_gpu(
                pred_xyz,
                complete_xyz,
                complete_labels,
                chunk_size,
            )
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            print("CUDA out of memory in label assignment, fallback to CPU KDTree.", flush=True)

    tree = cKDTree(complete_xyz)
    _, nearest_indices = tree.query(pred_xyz, k=1, workers=-1)
    assigned_labels = complete_labels[nearest_indices]

    return np.column_stack((pred_xyz, assigned_labels))


def assign_nearest_complete_labels_gpu(pred_xyz, complete_xyz, complete_labels, chunk_size):
    pred_tensor = torch.as_tensor(pred_xyz, dtype=torch.float32, device=EVAL_DEVICE)
    complete_tensor = torch.as_tensor(complete_xyz, dtype=torch.float32, device=EVAL_DEVICE)
    labels_tensor = torch.as_tensor(complete_labels, device=EVAL_DEVICE)

    assigned_chunks = []
    for start in range(0, pred_tensor.shape[0], chunk_size):
        end = min(start + chunk_size, pred_tensor.shape[0])
        distances = torch.cdist(pred_tensor[start:end], complete_tensor)
        nearest_indices = torch.argmin(distances, dim=1)
        assigned_chunks.append(labels_tensor[nearest_indices])

    assigned_labels = torch.cat(assigned_chunks, dim=0).detach().cpu().numpy()
    return np.column_stack((pred_xyz, assigned_labels))


def save_pred_as_txt(pred_obj, output_path):
    """Save assigned pred point cloud as txt."""
    pred_obj = np.asarray(pred_obj)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels_are_int = np.all(np.equal(pred_obj[:, -1], pred_obj[:, -1].astype(np.int64)))
    fmt = ["%.8f"] * pred_obj.shape[1]
    fmt[-1] = "%d" if labels_are_int else "%.8f"
    np.savetxt(output_path, pred_obj, fmt=fmt)
    return output_path

##########################################
# If the predicted count differs from the target in the filename, apply farthest
# point sampling per part to preserve the approximate proportions of the parts.
# Global sampling can over- or undersample parts with different point distributions.


def find_part_complete_path(pred_path, complete_dir, extensions=SUPPORTED_EXTENSIONS):
    """
    Find the complete file that has the same sample name as pred_path.

    Exact filename is tried first. If the extension is different, files with the
    same stem and a supported extension are accepted.
    """
    pred_path = Path(pred_path)
    complete_dir = Path(complete_dir)
    extensions = {ext.lower() for ext in extensions}

    exact_path = complete_dir / pred_path.name
    if exact_path.is_file():
        return exact_path

    for ext in extensions:
        candidate = complete_dir / f"{pred_path.stem}{ext}"
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(f"Cannot find matching part complete file for: {pred_path.name}")

def get_target_point_count(filename):
    """Read target point count from sample filename."""
    _, _, point_count, _ = parse_sample_filename(filename)
    return int(point_count)


def farthest_point_sample(points, sample_count):
    """FPS sample one part, starting from the point farthest from the centroid."""
    points = np.asarray(points)
    point_count = len(points)
    if sample_count >= point_count:
        return points.copy()
    if sample_count <= 0:
        return points[:0].copy()

    xyz = points[:, :3].astype(np.float32, copy=False)
    centroid = np.mean(xyz, axis=0)
    first_index = int(np.argmax(np.sum((xyz - centroid) ** 2, axis=1)))

    selected_indices = np.empty((sample_count,), dtype=np.int64)
    selected_indices[0] = first_index
    min_distances = np.sum((xyz - xyz[first_index]) ** 2, axis=1)

    for i in range(1, sample_count):
        next_index = int(np.argmax(min_distances))
        selected_indices[i] = next_index
        distances = np.sum((xyz - xyz[next_index]) ** 2, axis=1)
        min_distances = np.minimum(min_distances, distances)

    return points[selected_indices]


def allocate_sample_counts(part_counts, target_count):
    """
    Allocate sample counts by floor + largest remainders.

    The allocation is capped by each part's available point count and adjusted
    until the final total equals target_count.
    """
    labels = list(part_counts.keys())
    total_count = sum(part_counts.values())
    if target_count > total_count:
        raise ValueError("target_count cannot be larger than total point count")

    raw_counts = {
        label: target_count * part_counts[label] / total_count
        for label in labels
    }
    sample_counts = {
        label: min(int(np.floor(raw_counts[label])), part_counts[label])
        for label in labels
    }

    remaining = target_count - sum(sample_counts.values())
    while remaining > 0:
        candidates = [
            label for label in labels
            if sample_counts[label] < part_counts[label]
        ]
        if not candidates:
            break

        best_label = max(
            candidates,
            key=lambda label: (
                raw_counts[label] - np.floor(raw_counts[label]),
                part_counts[label] / total_count,
                part_counts[label],
            ),
        )
        sample_counts[best_label] += 1
        remaining -= 1

    return sample_counts


def downsample_by_part_fps(point_cloud, target_count):
    """
    Downsample a labeled point cloud by part ratio and FPS.

    Labels are read from the last column. Each part starts FPS from the point
    farthest from that part's centroid.
    """
    point_cloud = np.asarray(point_cloud)
    actual_count = len(point_cloud)

    if target_count == actual_count:
        return point_cloud.copy()
    if target_count > actual_count:
        raise ValueError("target_count cannot be larger than point cloud count")
    if point_cloud.ndim != 2 or point_cloud.shape[1] < 4:
        raise ValueError("point_cloud must have at least 4 columns: x, y, z, label")

    labels = point_cloud[:, -1]
    unique_labels, counts = np.unique(labels, return_counts=True)
    part_counts = {
        label: int(count)
        for label, count in zip(unique_labels, counts)
    }
    sample_counts = allocate_sample_counts(part_counts, target_count)

    sampled_parts = []
    for label in unique_labels:
        part_points = point_cloud[labels == label]
        sampled_parts.append(farthest_point_sample(part_points, sample_counts[label]))

    sampled = np.vstack(sampled_parts)
    if len(sampled) != target_count:
        raise RuntimeError(f"Downsample count mismatch: {len(sampled)} != {target_count}")

    return sampled


def save_downsampled_txt(point_cloud, output_dir, filename):
    """Save downsampled point cloud to output_dir as a txt file."""
    output_path = Path(output_dir) / f"{Path(filename).stem}.txt"
    return save_pred_as_txt(point_cloud, output_path)


def downsample_by_filename_rule(
    pred_obj,
    pred_filename,
    part_complete_obj,
    part_complete_filename,
    # output_dir_complete=OUTPUT_DIR_COMPLETE,
    # output_dir_partial=OUTPUT_DIR_PARTIAL,
):
    """
    Apply point-count rules from filename and save downsampled results.

    Return sampled_pred, sampled_complete, saved_path.

    1. If filename count equals pred point count, return pred_obj and part_complete_obj.
    2. If filename count is smaller, downsample pred_obj.
    3. If filename count is larger, downsample part_complete_obj to pred count.
    """
    target_count = get_target_point_count(pred_filename)
    actual_pred_count = len(pred_obj)

    if target_count == actual_pred_count:
        return pred_obj.copy(), part_complete_obj.copy(), None

    if target_count < actual_pred_count:
        sampled_pred = downsample_by_part_fps(pred_obj, target_count)
        # saved_path = save_downsampled_txt(sampled_pred, output_dir_partial, pred_filename)
        # return sampled_pred, saved_path
        return sampled_pred, part_complete_obj.copy(), None

    sampled_complete = downsample_by_part_fps(part_complete_obj, actual_pred_count)
    # saved_path = save_downsampled_txt(
    #     sampled_complete,
    #     output_dir_complete,
    #     part_complete_filename,
    # )
    # return sampled_complete, saved_path
    return pred_obj.copy(), sampled_complete, None

##########################################################
# Identify which target parts listed in the filename were correctly reconstructed.


def format_part_id(part_id):
    """Format a part label as a stable filename token."""
    part_id = float(part_id)
    if part_id.is_integer():
        return str(int(part_id))
    return f"{part_id:g}"


def sort_part_ids(part_ids):
    """Sort numeric part ids numerically and other ids lexicographically."""
    return sorted(part_ids, key=lambda value: int(value) if str(value).isdigit() else str(value))


def calculate_part_knn_distance_threshold(part_points, knn_point_num=KNN_POINT_NUM):
    """
    Calculate one dynamic distance threshold for a complete part.

    First calculate each point's mean distance to its nearest knn_point_num
    neighbors inside the same part, then average those per-point values into
    one part-level threshold.
    """
    xyz = np.asarray(part_points[:, :3], dtype=np.float32)
    point_count = len(xyz)
    if point_count <= 1:
        return 0.0

    neighbor_count = min(knn_point_num, point_count - 1)
    if EVAL_DEVICE.type == "cuda":
        try:
            xyz_tensor = torch.as_tensor(xyz, dtype=torch.float32, device=EVAL_DEVICE)
            distances = torch.cdist(xyz_tensor, xyz_tensor)
            distances.fill_diagonal_(float("inf"))
            nearest_distances = torch.topk(
                distances,
                k=neighbor_count,
                dim=1,
                largest=False,
            ).values
            return float(nearest_distances.mean().detach().cpu().item())
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            print("CUDA out of memory in part KNN threshold, fallback to CPU.", flush=True)

    diff = xyz[:, None, :] - xyz[None, :, :]
    distances = np.sqrt(np.sum(diff * diff, axis=2))
    np.fill_diagonal(distances, np.inf)
    nearest_distances = np.partition(distances, neighbor_count - 1, axis=1)[:, :neighbor_count]
    point_thresholds = np.mean(nearest_distances, axis=1)
    return float(np.mean(point_thresholds))


def has_neighbor_within_threshold(query_points, reference_points, threshold, chunk_size=GPU_CHUNK_SIZE):
    """Return mask for query points that have any reference point within threshold."""
    query_xyz = np.asarray(query_points[:, :3], dtype=np.float32)
    reference_xyz = np.asarray(reference_points[:, :3], dtype=np.float32)
    if len(reference_xyz) == 0:
        return np.zeros((len(query_xyz),), dtype=bool)

    if EVAL_DEVICE.type == "cuda":
        try:
            return has_neighbor_within_threshold_gpu(
                query_xyz,
                reference_xyz,
                threshold,
                chunk_size,
            )
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            print("CUDA out of memory in threshold neighbor query, fallback to CPU.", flush=True)

    threshold2 = threshold * threshold
    has_neighbor = np.zeros((len(query_xyz),), dtype=bool)
    for start in range(0, len(query_xyz), chunk_size):
        end = min(start + chunk_size, len(query_xyz))
        diff = query_xyz[start:end, None, :] - reference_xyz[None, :, :]
        min_dist2 = np.min(np.sum(diff * diff, axis=2), axis=1)
        has_neighbor[start:end] = min_dist2 < threshold2
    return has_neighbor


def has_neighbor_within_threshold_gpu(query_xyz, reference_xyz, threshold, chunk_size):
    query_tensor = torch.as_tensor(query_xyz, dtype=torch.float32, device=EVAL_DEVICE)
    reference_tensor = torch.as_tensor(reference_xyz, dtype=torch.float32, device=EVAL_DEVICE)
    mask_chunks = []
    for start in range(0, query_tensor.shape[0], chunk_size):
        end = min(start + chunk_size, query_tensor.shape[0])
        distances = torch.cdist(query_tensor[start:end], reference_tensor)
        mask_chunks.append(torch.amin(distances, dim=1) < threshold)
    return torch.cat(mask_chunks, dim=0).detach().cpu().numpy().astype(bool)


def calculate_reconstruction_parts(
    sampled_pred,
    sampled_complete,
    pred_filename,
    knn_point_num=KNN_POINT_NUM,
    iou=IOU_THRESHOLD,
):
    """
    Return the correctly reconstructed target parts for one object.

    A complete part is reconstructed when more than iou of its points can find
    a same-label pred point whose distance is smaller than that part's KNN mean
    distance threshold.
    """
    sampled_pred = np.asarray(sampled_pred)
    sampled_complete = np.asarray(sampled_complete)
    if sampled_pred.ndim != 2 or sampled_pred.shape[1] < 4:
        raise ValueError("sampled_pred must have at least 4 columns: x, y, z, label")
    if sampled_complete.ndim != 2 or sampled_complete.shape[1] < 4:
        raise ValueError("sampled_complete must have at least 4 columns: x, y, z, label")

    _, _, _, filename_part_ids = parse_sample_filename(pred_filename)
    target_parts = {str(part_id) for part_id in filename_part_ids}

    pred_labels = sampled_pred[:, -1]
    complete_labels = sampled_complete[:, -1]
    right_parts = set()

    for label in np.unique(complete_labels):
        part_id = format_part_id(label)
        if part_id not in target_parts:
            continue

        complete_part = sampled_complete[complete_labels == label]
        pred_part = sampled_pred[pred_labels == label]
        part_total_num = len(complete_part)
        if part_total_num == 0:
            continue

        dis_threshold = calculate_part_knn_distance_threshold(
            complete_part,
            knn_point_num,
        )
        rebuilt_mask = has_neighbor_within_threshold(
            complete_part,
            pred_part,
            dis_threshold,
        )
        recon_num = int(np.sum(rebuilt_mask))
        if recon_num / part_total_num > iou:
            right_parts.add(part_id)

    return sort_part_ids(right_parts)


def build_reconstruction_result_filename(old_filename, right_parts):
    """Build a filename with the correctly reconstructed part IDs."""
    tokens = [
        Path(old_filename).stem,
        "right",
        *right_parts,
        "",
    ]
    return "_".join(tokens) + ".txt"


def save_reconstruction_result(
    sampled_pred,
    old_filename,
    output_dir,
    right_parts,
):
    """Save sampled_pred with the correctly reconstructed part IDs in its filename."""
    output_path = Path(output_dir) / build_reconstruction_result_filename(
        old_filename,
        right_parts,
    )
    return save_pred_as_txt(sampled_pred, output_path)


####################################################

def process_pred_labels(
    pred_dir,
    complete_dir,
    output_dir,
    # output_dir_complete=OUTPUT_DIR_COMPLETE,
    # output_dir_partial=OUTPUT_DIR_PARTIAL,
    extensions=SUPPORTED_EXTENSIONS,
):
    """
    For each pred file, match the selected complete sample by object name,
    assign nearest complete labels to pred points, and save the result as txt.
    """
    pred_dir = Path(pred_dir)
    complete_dir = Path(complete_dir)
    output_dir = Path(output_dir)
    extensions = {ext.lower() for ext in extensions}

    complete_file_names = get_largest_part_samples(complete_dir, extensions)
    complete_sample_map = build_complete_sample_map(complete_file_names)

    saved_paths = []
    group_stats = {
        group_name: {
            "sample_count": 0,
            "point_count_correct_num": 0,
            "chamfer_sum": 0.0,
            "total_right_num": 0,
            "total_target_part_num": 0,
        }
        for group_name in POINT_COUNT_GROUPS
    }

    def update_group(group_name, cd_value, count_correct, right_num, target_part_num):
        stats = group_stats[group_name]
        stats["sample_count"] += 1
        stats["chamfer_sum"] += cd_value
        if count_correct:
            stats["point_count_correct_num"] += 1
        stats["total_right_num"] += right_num
        stats["total_target_part_num"] += target_part_num

    for pred_path in pred_dir.iterdir():
        if not pred_path.is_file() or pred_path.suffix.lower() not in extensions:
            continue

        print(f"Processing: {pred_path.name}", flush=True)
        _, object_name, point_count, filename_part_ids = parse_sample_filename(pred_path.name)
        target_part_num = len(filename_part_ids)
        complete_file_name = complete_sample_map.get(object_name)
        if complete_file_name is None:
            print(f"Skip unmatched pred file: {pred_path.name}", flush=True)
            continue

        complete_path = complete_dir / complete_file_name
        try:
            part_complete_path = find_part_complete_path(pred_path, complete_dir, extensions)
        except FileNotFoundError as exc:
            print(f"Skip unmatched part complete file: {exc}", flush=True)
            continue

        pred_obj = load_point_cloud(pred_path)
        part_complete_obj = load_point_cloud(part_complete_path)

        cd_result = chamfer_distance(part_complete_obj, pred_obj)
        count_correct = is_pred_point_count_correct(pred_obj, part_complete_path)

        print(
            f"{pred_path.name}: "
            f"chamfer={cd_result['chamfer']:.8f}, "
            f"complete_to_pred={cd_result['complete_to_pred']:.8f}, "
            f"pred_to_complete={cd_result['pred_to_complete']:.8f}, "
            f"count_correct={int(count_correct)}",
            flush=True,
        )

        complete_obj = load_point_cloud(complete_path)
        assigned_pred_obj = assign_nearest_complete_labels(pred_obj, complete_obj)

        sampled_pred, sampled_complete, _ = downsample_by_filename_rule(
            assigned_pred_obj,
            pred_path.name,
            part_complete_obj,
            part_complete_path.name,
            # output_dir_complete,
            # output_dir_partial,
        )
        right_parts = calculate_reconstruction_parts(
            sampled_pred,
            sampled_complete,
            pred_path.name,
        )
        right_num = len(right_parts)
        if point_count in group_stats:
            update_group(
                point_count,
                cd_result["chamfer"],
                count_correct,
                right_num,
                target_part_num,
            )
        update_group(
            "all",
            cd_result["chamfer"],
            count_correct,
            right_num,
            target_part_num,
        )
        right_ratio = right_num / target_part_num if target_part_num else 0.0
        print(
            f"{pred_path.name}: "
            f"right={right_ratio:.4f}, "
            f"total_parts={target_part_num}",
            flush=True,
        )
        # saved_paths.append(
        #     save_reconstruction_result(
        #         sampled_pred,
        #         pred_path.name,
        #         output_dir,
        #         right_parts,
        #     )
        # )

    summary = {}
    for group_name, stats in group_stats.items():
        sample_count = stats["sample_count"]
        total_num = stats["total_target_part_num"]
        mean_chamfer = stats["chamfer_sum"] / sample_count if sample_count else 0.0
        point_count_accuracy = stats["point_count_correct_num"] / sample_count if sample_count else 0.0
        summary[group_name] = {
            "right_ratio": stats["total_right_num"] / total_num if total_num else 0.0,
            "total_num": total_num,
            "sample_count": sample_count,
            "mean_chamfer": mean_chamfer,
            "point_count_accuracy": point_count_accuracy,
        }

    return saved_paths, summary


def print_group_summary(group_name, summary):
    """Print one point-count group summary."""
    print(
        f"{group_name}: "
        f"Samples={summary['sample_count']}, "
        f"Mean chamfer={summary['mean_chamfer']:.8f}, "
        f"Point count accuracy={summary['point_count_accuracy']:.4f}, "
        f"right={summary['right_ratio']:.4f}, "
        f"total_parts={summary['total_num']}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate point-cloud predictions for a model YAML")
    parser.add_argument("--config", required=True, help="Path to the model YAML")
    parser.add_argument(
        "--pred-dir", type=Path, help="Prediction directory (default: runs/<model.NAME>/pred_file)"
    )
    parser.add_argument(
        "--complete-dir", type=Path, help="Ground-truth directory (default: <PCN_PATH>/<test subset>/complete)"
    )
    args = parser.parse_args()

    cfg = cfg_from_yaml_file(args.config)
    model_name = cfg.model.NAME
    pred_dir = args.pred_dir or Path("runs") / model_name / "pred_file"
    complete_dir = args.complete_dir
    if complete_dir is None:
        test_cfg = cfg.dataset.test
        pcn_path = test_cfg.others.get("PCN_PATH", test_cfg._base_.get("PCN_PATH"))
        if not pcn_path:
            parser.error("The test dataset config must set PCN_PATH, or pass --complete-dir.")
        complete_dir = Path(pcn_path) / test_cfg.others.subset / "complete"
        nested_complete_dir = complete_dir / "complete"
        if nested_complete_dir.is_dir():
            complete_dir = nested_complete_dir

    if not pred_dir.is_dir():
        parser.error(f"Prediction directory does not exist: {pred_dir}. Run test.py first or pass --pred-dir.")
    if not complete_dir.is_dir():
        parser.error(f"Ground-truth directory does not exist: {complete_dir}. Check PCN_PATH or pass --complete-dir.")

    output_dir = Path("tmp") / model_name
    log_path = Path.cwd() / f"{model_name}.txt"
    print(f"Log file: {log_path}", flush=True)

    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        with redirect_stdout(log_file):
            print(f"Predictions: {pred_dir}")
            print(f"Ground truth: {complete_dir}")
            print(f"Eval device: {EVAL_DEVICE}")
            saved_paths, summary = process_pred_labels(pred_dir, complete_dir, output_dir)
            print(f"Saved files: {len(saved_paths)}", flush=True)
            for group_name in POINT_COUNT_GROUPS:
                print_group_summary(group_name, summary[group_name])


if __name__ == "__main__":
    main()
