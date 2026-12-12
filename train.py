import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import inspect
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import build_dataset_from_cfg
from datasets.build import DATASET_MODULES
from models import build_model_from_cfg
from models.build import MODEL_MODULES
from utils.config import cfg_from_yaml_file
from utils.misc import GradualWarmupScheduler, seprate_point_cloud, set_random_seed


DEFAULT_RANDOM_SEED = 2027


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal single-process PoinTr training")
    parser.add_argument("--config", required=True, help="Path to a PoinTr yaml config")
    parser.add_argument("--output", default="runs", help="Root directory for checkpoints")
    parser.add_argument("--device", default="cuda:0", help="cuda:0 or cpu")
    parser.add_argument("--epochs", type=int, default=None, help="Override config.max_epoch")
    parser.add_argument("--batch-size", type=int, default=None, help="Override train batch size")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--resume", default=None, help="Checkpoint to resume from")
    parser.add_argument("--auto-resume", action="store_true", help="Resume from <output>/<model.NAME>/last.pth if it exists")
    parser.add_argument("--pretrained", default=None, help="Checkpoint with model weights only")
    parser.add_argument("--val-freq", type=int, default=1)
    parser.add_argument("--no-val", action="store_true")
    parser.add_argument("--limit-train-batches", type=int, default=None)
    parser.add_argument("--limit-val-batches", type=int, default=None)
    return parser.parse_args()


def read_yaml(path):
    with open(path, "r") as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def log_result(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def format_duration(total_seconds):
    total_seconds = int(total_seconds)
    days, remainder = divmod(total_seconds, 24 * 60 * 60)
    hours, remainder = divmod(remainder, 60 * 60)
    minutes, seconds = divmod(remainder, 60)
    return f"{days}d {hours:02d}h {minutes:02d}m {seconds:02d}s"


def resolve_output_dir(output_root, model_name):
    output_dir = Path(output_root)
    if output_dir.name != model_name:
        output_dir = output_dir / model_name
    return output_dir


def module_to_path(module_name):
    return Path(*module_name.split(".")).with_suffix(".py")


def copy_file(src, dst):
    src = Path(src)
    if not src.exists():
        print(f"warning: skip missing file snapshot source: {src}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def collect_dataset_config_paths(raw_cfg):
    paths = []
    dataset_cfg = raw_cfg.get("dataset", {})
    for split_name in ["train", "val", "test"]:
        split_cfg = dataset_cfg.get(split_name)
        if isinstance(split_cfg, dict) and "_base_" in split_cfg:
            paths.append(Path(split_cfg["_base_"]))
    return sorted(set(paths))


def save_experiment_snapshot(output_dir, config_path, raw_cfg, cfg):
    snapshot_dir = output_dir / "experiment_files"

    config_path = Path(config_path)
    model_cfg_dir = snapshot_dir / "PCN_models"
    copy_file(config_path, model_cfg_dir / config_path.name)

    for dataset_cfg_path in collect_dataset_config_paths(raw_cfg):
        copy_file(dataset_cfg_path, snapshot_dir / "dataset_configs" / dataset_cfg_path.name)

    copy_file(Path(__file__), snapshot_dir / "train.py")
    copy_file("infer.py", snapshot_dir / "infer.py")

    model_name = cfg.model.NAME
    model_module = MODEL_MODULES.get(model_name)
    if model_module is not None:
        model_path = module_to_path(model_module)
    else:
        model_path = Path("models") / f"{model_name}.py"
    copy_file(model_path, snapshot_dir / "models" / model_path.name)

    dataset_names = {cfg.dataset.train._base_.NAME}
    if hasattr(cfg.dataset, "val"):
        dataset_names.add(cfg.dataset.val._base_.NAME)
    if hasattr(cfg.dataset, "test"):
        dataset_names.add(cfg.dataset.test._base_.NAME)

    for dataset_name in sorted(dataset_names):
        dataset_module = DATASET_MODULES.get(dataset_name)
        if dataset_module is not None:
            dataset_path = module_to_path(dataset_module)
        else:
            dataset_path = Path("datasets") / f"{dataset_name}.py"
        copy_file(dataset_path, snapshot_dir / "datasets" / dataset_path.name)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_loader(split_cfg, batch_size, num_workers, train, seed):
    dataset = build_dataset_from_cfg(split_cfg._base_, split_cfg.others)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def unpack_batch(batch, split_cfg, device):
    _, _, data = batch
    dataset_name = split_cfg._base_.NAME
    npoints = split_cfg._base_.N_POINTS

    if dataset_name in ["PCN", "PCNv2", "PCNDataset_rebuttle_condition", "Completion3D", "Projected_ShapeNet"]:
        if len(data) == 4:
            partial, gt, token_ids, gt_lengths = data
            return {
                "partial": partial.to(device, non_blocking=True),
                "gt": gt.to(device, non_blocking=True),
                "token_ids": token_ids.to(device, non_blocking=True),
                "gt_lengths": gt_lengths.to(device, non_blocking=True),
            }
        partial, gt = data
        return {
            "partial": partial.to(device, non_blocking=True),
            "gt": gt.to(device, non_blocking=True),
            "token_ids": None,
            "gt_lengths": None,
        }

    if dataset_name == "ShapeNet":
        gt = data.to(device, non_blocking=True)
        partial, _ = seprate_point_cloud(
            gt,
            npoints,
            [int(npoints * 1 / 4), int(npoints * 3 / 4)],
            fixed_points=None,
        )
        return {
            "partial": partial.to(device, non_blocking=True),
            "gt": gt,
            "token_ids": None,
            "gt_lengths": None,
        }

    raise NotImplementedError(f"Unsupported dataset for training: {dataset_name}")


def call_model(model, batch_data):
    forward_params = inspect.signature(model.forward).parameters
    kwargs = {}
    if "token_ids" in forward_params:
        kwargs["token_ids"] = batch_data.get("token_ids")
    if "gt_lengths" in forward_params:
        kwargs["gt_lengths"] = batch_data.get("gt_lengths")
    return model(batch_data["partial"], **kwargs)


def chamfer_variable(chamfer, pred, gt, gt_lengths=None):
    if not isinstance(pred, list) and gt_lengths is None:
        return chamfer(pred, gt)

    batch_size = len(pred) if isinstance(pred, list) else pred.shape[0]
    losses = []
    for batch_index in range(batch_size):
        pred_item = pred[batch_index].unsqueeze(0) if isinstance(pred, list) else pred[batch_index:batch_index + 1]
        gt_item = gt[batch_index:batch_index + 1]
        if gt_lengths is not None:
            gt_length = int(gt_lengths[batch_index].item())
            gt_length = max(1, min(gt_length, gt.shape[1]))
            gt_item = gt_item[:, :gt_length, :].contiguous()
        losses.append(chamfer(pred_item, gt_item))
    return torch.stack(losses).mean()


def build_optimizer(model, cfg):
    opt_cfg = cfg.optimizer
    kwargs = dict(opt_cfg.kwargs)
    params = [p for p in model.parameters() if p.requires_grad]
    if opt_cfg.type == "AdamW":
        return torch.optim.AdamW(params, **kwargs)
    if opt_cfg.type == "Adam":
        return torch.optim.Adam(params, **kwargs)
    if opt_cfg.type == "SGD":
        return torch.optim.SGD(params, **kwargs)
    raise NotImplementedError(f"Unsupported optimizer: {opt_cfg.type}")


def build_scheduler(optimizer, cfg, epochs):
    sched_cfg = cfg.scheduler
    if sched_cfg.type == "LambdaLR":
        decay_step = sched_cfg.kwargs.decay_step
        lr_decay = sched_cfg.kwargs.lr_decay
        lowest_decay = sched_cfg.kwargs.lowest_decay
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: max(lr_decay ** (epoch / decay_step), lowest_decay),
        )
    if sched_cfg.type == "StepLR":
        return torch.optim.lr_scheduler.StepLR(optimizer, **dict(sched_cfg.kwargs))
    if sched_cfg.type == "CosLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=getattr(sched_cfg.kwargs, "t_max", epochs),
            eta_min=getattr(sched_cfg.kwargs, "min_lr", 0.0),
        )
    if sched_cfg.type == "GradualWarmup":
        after_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **dict(sched_cfg.kwargs_1))
        return GradualWarmupScheduler(
            optimizer,
            after_scheduler=after_scheduler,
            **dict(sched_cfg.kwargs_2),
        )
    return None


def load_state(model, optimizer, scheduler, checkpoint_path, device, resume=False):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict):
        state = checkpoint.get("model") or checkpoint.get("base_model") or checkpoint
    else:
        state = checkpoint
    state = {key.replace("module.", ""): value for key, value in state.items()}
    model.load_state_dict(state, strict=False)

    start_epoch = 0
    best_metric = float("inf")
    if resume and isinstance(checkpoint, dict):
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        checkpoint_best_metric = checkpoint.get("best_metric")
        if checkpoint_best_metric is not None:
            best_metric = float(checkpoint_best_metric)
        if optimizer is not None and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None and checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
    return start_epoch, best_metric


def save_checkpoint(path, model, optimizer, scheduler, epoch, cfg, args, best_metric=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "best_metric": best_metric,
            "model_name": cfg.model.NAME,
            "config": args.config,
        },
        path,
    )


@torch.no_grad()
def validate(model, loader, split_cfg, device, limit_batches=None):
    from extensions.chamfer_dist import ChamferDistanceL1, ChamferDistanceL2

    model.eval()
    chamfer_l1 = ChamferDistanceL1()
    chamfer_l2 = ChamferDistanceL2()
    total_l1 = 0.0
    total_l2 = 0.0
    count = 0

    for batch_idx, batch in enumerate(loader):
        if limit_batches is not None and batch_idx >= limit_batches:
            break
        batch_data = unpack_batch(batch, split_cfg, device)
        pred = call_model(model, batch_data)[-1]
        total_l1 += chamfer_variable(chamfer_l1, pred, batch_data["gt"], batch_data.get("gt_lengths")).item()
        total_l2 += chamfer_variable(chamfer_l2, pred, batch_data["gt"], batch_data.get("gt_lengths")).item()
        count += 1

    if count == 0:
        return {"cd_l1": 0.0, "cd_l2": 0.0}
    return {"cd_l1": total_l1 / count, "cd_l2": total_l2 / count}


def get_consider_metric(cfg):
    metric = getattr(cfg, "consider_metric", "CDL1").lower()
    if metric == "cdl2":
        return "cd_l2"
    return "cd_l1"


def log_run_config(args, raw_cfg, cfg, epochs, batch_size, output_dir, device):
    print("========== run config ==========", flush=True)
    print(f"config: {args.config}", flush=True)
    print(f"output_dir: {output_dir}", flush=True)
    print(f"device: {device}", flush=True)
    print(f"model: {cfg.model.NAME}", flush=True)
    print(f"epochs: {epochs}", flush=True)
    print(f"batch_size: {batch_size}", flush=True)
    print(f"num_workers: {args.num_workers}", flush=True)
    print(f"random_seed: {args.seed}", flush=True)
    print(f"optimizer: {cfg.optimizer.type}", flush=True)
    print(f"scheduler: {cfg.scheduler.type}", flush=True)
    print(f"consider_metric: {getattr(cfg, 'consider_metric', 'CDL1')}", flush=True)
    for split_name in ["train", "val", "test"]:
        if hasattr(cfg.dataset, split_name):
            split_cfg = getattr(cfg.dataset, split_name)
            print(
                f"dataset.{split_name}: {split_cfg._base_.NAME} "
                f"base={raw_cfg['dataset'][split_name]['_base_']} "
                f"others={dict(split_cfg.others)}",
                flush=True,
            )
    print("========== yaml ==========", flush=True)
    print(yaml.dump(raw_cfg, sort_keys=False, allow_unicode=True), flush=True)
    print("======== end yaml ========", flush=True)


def main():
    args = parse_args()
    set_random_seed(args.seed, deterministic=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    raw_cfg = read_yaml(args.config)
    cfg = cfg_from_yaml_file(args.config)
    epochs = args.epochs if args.epochs is not None else int(cfg.max_epoch)
    batch_size = args.batch_size if args.batch_size is not None else int(cfg.total_bs)
    output_dir = resolve_output_dir(args.output, cfg.model.NAME)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.log"
    with open(log_path, "a", buffering=1) as log_file:
        with redirect_stdout(log_file), redirect_stderr(log_file):
            run_training(args, raw_cfg, cfg, epochs, batch_size, output_dir, device, log_path)


def run_training(args, raw_cfg, cfg, epochs, batch_size, output_dir, device, log_path):
    training_start_time = time.monotonic()
    save_experiment_snapshot(output_dir, args.config, raw_cfg, cfg)
    print(f"training log will be saved to: {log_path}")
    print(f"checkpoints will be saved to: {output_dir}")
    print(f"experiment files snapshot: {output_dir / 'experiment_files'}")
    log_run_config(args, raw_cfg, cfg, epochs, batch_size, output_dir, device)

    train_loader = build_loader(
        cfg.dataset.train, batch_size, args.num_workers, train=True, seed=args.seed
    )
    val_loader = None
    if not args.no_val:
        val_loader = build_loader(
            cfg.dataset.val, 1, args.num_workers, train=False, seed=args.seed
        )

    model = build_model_from_cfg(cfg.model).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, epochs)

    start_epoch = 0
    best_metric = float("inf")
    if args.pretrained:
        load_state(model, None, None, args.pretrained, device, resume=False)
    if args.auto_resume and args.resume is None:
        last_checkpoint = output_dir / "last.pth"
        if last_checkpoint.exists():
            args.resume = str(last_checkpoint)
    if args.resume:
        start_epoch, best_metric = load_state(model, optimizer, scheduler, args.resume, device, resume=True)
        print(f"resume from {args.resume}, start_epoch={start_epoch + 1}")
        if best_metric < float("inf"):
            print(f"best val metric so far: {best_metric:.6f}")

    metric_key = get_consider_metric(cfg)

    for epoch in range(start_epoch, epochs):
        model.train()
        running = 0.0
        running_sparse = 0.0
        running_dense = 0.0
        steps = 0
        for batch_idx, batch in enumerate(train_loader):
            if args.limit_train_batches is not None and batch_idx >= args.limit_train_batches:
                break
            batch_data = unpack_batch(batch, cfg.dataset.train, device)
            ret = call_model(model, batch_data)
            sparse_loss, dense_loss = model.get_loss(ret, batch_data["gt"])
            loss = sparse_loss + dense_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), getattr(cfg, "grad_norm_clip", 10.0))
            optimizer.step()

            running += loss.item()
            running_sparse += sparse_loss.item()
            running_dense += dense_loss.item()
            steps += 1

        if scheduler is not None:
            scheduler.step()

        avg_loss = running / max(steps, 1)
        avg_sparse = running_sparse / max(steps, 1)
        avg_dense = running_dense / max(steps, 1)
        log_result(
            f"epoch={epoch + 1}/{epochs} "
            f"train_loss={avg_loss:.6f} "
            f"sparse_loss={avg_sparse:.6f} "
            f"dense_loss={avg_dense:.6f} "
            f"steps={steps}"
        )

        save_checkpoint(str(output_dir / "last.pth"), model, optimizer, scheduler, epoch, cfg, args, best_metric)
        if val_loader is not None and (epoch + 1) % args.val_freq == 0:
            metrics = validate(model, val_loader, cfg.dataset.val, device, args.limit_val_batches)
            log_result(f"epoch={epoch + 1}/{epochs} val_cd_l1={metrics['cd_l1']:.6f} val_cd_l2={metrics['cd_l2']:.6f}")
            current_metric = metrics[metric_key]
            if current_metric < best_metric:
                best_metric = current_metric
                save_checkpoint(str(output_dir / "best.pth"), model, optimizer, scheduler, epoch, cfg, args, best_metric)
                save_checkpoint(str(output_dir / "last.pth"), model, optimizer, scheduler, epoch, cfg, args, best_metric)
                log_result(f"new best {metric_key}={best_metric:.6f}, saved to {output_dir / 'best.pth'}")

    total_training_time = time.monotonic() - training_start_time
    log_result(f"training completed, total_time={format_duration(total_training_time)} ({total_training_time:.2f}s)")


if __name__ == "__main__":
    main()
