import argparse
import inspect
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import build_dataset_from_cfg
from models import build_model_from_cfg
from utils.config import cfg_from_yaml_file
from utils.misc import worker_init_fn


def parse_args():
    parser = argparse.ArgumentParser(description="Run test split inference and save predicted point clouds")
    parser.add_argument("--config", required=True, help="Path to model yaml, e.g. ./cfgs/PCN_models/PointAttN.yaml")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path. Default: runs/<model.NAME>/best.pth")
    parser.add_argument("--output", default="runs", help="Checkpoint/output root. Default: runs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override test batch size")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0", help="Inference device. Default: cuda:0")
    return parser.parse_args()


def resolve_device(device_name):
    device = torch.device(device_name)
    if device.type == "cuda":
        try:
            torch.empty(1, device=device)
        except RuntimeError as exc:
            visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
            raise SystemExit(
                f"Cannot initialize inference on {device} "
                f"(CUDA_VISIBLE_DEVICES={visible_devices!r}): {exc}\n"
                "On this cluster, run inference inside a GPU allocation "
                "(gpu-sbatch or gpu-shell) and use --device cuda:0 for a single GPU."
            ) from exc
    return device


def resolve_output_dir(output_root, model_name):
    output_dir = Path(output_root)
    if output_dir.name != model_name:
        output_dir = output_dir / model_name
    return output_dir


def align_token_config_with_checkpoint(model_cfg, state_dict):
    token_embedding_key = "token_encoder.token_embedding.weight"
    position_embedding_key = "token_encoder.position_embedding.weight"

    if token_embedding_key in state_dict:
        model_cfg.token_vocab_size = int(state_dict[token_embedding_key].shape[0])
    if position_embedding_key in state_dict:
        model_cfg.token_max_len = int(state_dict[position_embedding_key].shape[0])


def load_model(cfg, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("model") or checkpoint.get("base_model") or checkpoint
    state = {key.replace("module.", ""): value for key, value in state.items()}

    align_token_config_with_checkpoint(cfg.model, state)
    model = build_model_from_cfg(cfg.model).to(device)
    load_result = model.load_state_dict(state, strict=False)
    if load_result.missing_keys:
        print("Missing keys:", ", ".join(load_result.missing_keys))
    if load_result.unexpected_keys:
        print("Unexpected keys:", ", ".join(load_result.unexpected_keys))
    model.eval()
    return model


def build_loader(split_cfg, batch_size, num_workers):
    dataset = build_dataset_from_cfg(split_cfg._base_, split_cfg.others)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
    )


def unpack_batch(batch, split_cfg, device):
    taxonomy_ids, model_ids, data = batch
    dataset_name = split_cfg._base_.NAME

    if dataset_name in ["PCN", "PCNv2", "PCNDataset_rebuttle_condition", "Completion3D", "Projected_ShapeNet"]:
        if len(data) >= 4:
            partial, gt, token_ids, gt_lengths = data[:4]
            return {
                "taxonomy_ids": taxonomy_ids,
                "model_ids": model_ids,
                "partial": partial.float().to(device, non_blocking=True),
                "gt": gt.float().to(device, non_blocking=True),
                "token_ids": token_ids.long().to(device, non_blocking=True),
                "gt_lengths": gt_lengths.long().to(device, non_blocking=True),
            }
        partial, gt = data
        return {
            "taxonomy_ids": taxonomy_ids,
            "model_ids": model_ids,
            "partial": partial.float().to(device, non_blocking=True),
            "gt": gt.float().to(device, non_blocking=True),
            "token_ids": None,
            "gt_lengths": None,
        }

    raise NotImplementedError(f"Unsupported dataset for test: {dataset_name}")


def call_model(model, batch_data):
    forward_params = inspect.signature(model.forward).parameters
    kwargs = {}
    if "token_ids" in forward_params:
        kwargs["token_ids"] = batch_data.get("token_ids")
    if "gt_lengths" in forward_params:
        kwargs["gt_lengths"] = batch_data.get("gt_lengths")
    return model(batch_data["partial"], **kwargs)


def final_prediction(model_output):
    pred = model_output[-1] if isinstance(model_output, (tuple, list)) else model_output
    return pred


def save_txt(points, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    points = points.detach().cpu()
    with open(path, "w") as f:
        for point in points:
            f.write("{0} {1} {2}\n".format(point[0].item(), point[1].item(), point[2].item()))


def sample_name(dataset, sample_index, taxonomy_id, model_id):
    if hasattr(dataset, "file_list") and sample_index < len(dataset.file_list):
        sample = dataset.file_list[sample_index]
        name = sample.get("object_id") or sample.get("model_id")
        if name:
            return str(name)
    return f"{taxonomy_id}_{model_id}"


def main():
    args = parse_args()
    device = resolve_device(args.device)
    cfg = cfg_from_yaml_file(args.config)

    output_dir = resolve_output_dir(args.output, cfg.model.NAME)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else output_dir / "best.pth"
    pred_dir = checkpoint_path.parent / "pred_file"
    pred_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    batch_size = args.batch_size if args.batch_size is not None else int(cfg.total_bs)
    test_loader = build_loader(cfg.dataset.test, batch_size, args.num_workers)
    model = load_model(cfg, str(checkpoint_path), device)

    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Saving predictions to: {pred_dir}")

    saved = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="test")):
            batch_data = unpack_batch(batch, cfg.dataset.test, device)
            pred = final_prediction(call_model(model, batch_data))

            batch_size_actual = len(batch_data["model_ids"])
            for j in range(batch_size_actual):
                sample_index = batch_idx * test_loader.batch_size + j
                name = sample_name(
                    test_loader.dataset,
                    sample_index,
                    batch_data["taxonomy_ids"][j],
                    batch_data["model_ids"][j],
                )
                pred_item = pred[j] if not isinstance(pred, list) else pred[j]
                save_txt(pred_item, pred_dir / f"{name}.txt")
                saved += 1

    print(f"Saved {saved} prediction files.")


if __name__ == "__main__":
    main()
