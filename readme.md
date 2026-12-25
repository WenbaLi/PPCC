## Part-Conditioned Point Cloud Completion: From Whole-Shape Recovery to Controllable Part Reconstruction

### Dataset

Download the PPCC dataset from [Baidu Netdisk](https://pan.baidu.com/s/18nfJnLl0P-K52OAeO3aA-g?pwd=2027) using access code `2027`, or download `train.zip`, `test.zip`, and `val.zip` from [Hugging Face](https://huggingface.co/datasets/leeeba/PPCC/tree/main).

Extract the dataset into `data/PPCC/` relative to the project root. Each split contains input point clouds in `partial/` and ground-truth point clouds in `complete/`.

```text
data/
└── PPCC/
    ├── train/
    │   ├── complete/
    │   │   ├── 02691156_1d63eb2b1f78aa88acf77e718d93f3e1_4096_2_3.npy
    │   │   ├── 02691156_1d63eb2b1f78aa88acf77e718d93f3e1_8192_0.npy
    │   │   └── ...
    │   └── partial/
    │       ├── 1a56d596c77ad5936fa87a658faf1d26.npy
    │       ├── 1c8121e1ad6cd6fc7a480f3f1d55ed3f.npy
    │       └── ...
    ├── test/
    │   ├── complete/
    │   └── partial/
    └── val/
        ├── complete/
        └── partial/
```

Partial files use `<sample_id>.npy`. Ground-truth files use `<category_id>_<sample_id>_<point_count>_<part_id>[_<part_id>...].npy`. The loader matches each ground-truth file to a partial input in the same split by `sample_id`, so one partial input can be paired with multiple ground-truth files for different target parts or point counts.

To use a different dataset location, set `PCN_PATH` in [`cfgs/dataset_configs/PCN.yaml`](cfgs/dataset_configs/PCN.yaml). Keep the test ground-truth files extracted under `test/complete/` for evaluation.

### Installation

The reference environment uses Python 3.8.20, pip 25.0.1, and PyTorch 2.1.0 built for CUDA 12.1. The reference Linux host uses GCC 11.4.0.

From the project root, activate your Python environment and install the packages in [`requirements.txt`](requirements.txt).

```bash
python -m pip install -r requirements.txt
```

For the CUDA extensions and PointNet++ operators, follow the [PoinTr extension installation guide](https://github.com/yuxumin/PoinTr#building-pytorch-extensions-for-chamfer-distance-pointnet-and-knn). This repository includes a build script for its local extensions and the bundled PointNet++ source. Set `CUDA_HOME` to the toolkit installed on your machine and choose the compute capability for your GPU. The example uses CUDA 12.1 and an RTX 4090.

```bash
PYTHON="$(command -v python)" CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 \
  bash scripts/build_extensions.sh
```

To integrate another point-cloud completion network, use the implementations in [`models/`](models/) as examples for adapting its `forward` and `get_loss` interfaces. Register the model, add its module to `MODEL_MODULES` in [`models/build.py`](models/build.py), and create a matching YAML configuration in [`cfgs/PCN_models/`](cfgs/PCN_models/). Install any additional Python packages and build any native extensions required by the new network according to its own installation instructions.

### Training, testing, and evaluation

Run the following commands from the project root. Use the same model YAML for all three steps. Configurations are provided for `SnowFlakeNet`, `PointAttN`, and `SymmCompletion` in `cfgs/PCN_models/`.

1. `train.py` trains and validates the configured model and saves checkpoints under `runs/<model.NAME>/`.

   ```bash
   python train.py --config cfgs/PCN_models/SnowFlakeNet.yaml
   ```

2. `test.py` loads the best checkpoint by default and saves completed test point clouds as text files in `runs/<model.NAME>/pred_file/`. To use a different checkpoint, pass `--checkpoint`. Predictions are saved in `pred_file/` beside that checkpoint.

   ```bash
   python test.py --config cfgs/PCN_models/SnowFlakeNet.yaml
   ```

3. `eval_my.py` compares the saved predictions against the test ground truth and reports Chamfer distance, point-count accuracy, and the proportion of correctly reconstructed target parts. It writes the report to `<model.NAME>.txt`. Use `--pred-dir` if the test predictions are in a different directory.

   ```bash
   python eval_my.py --config cfgs/PCN_models/SnowFlakeNet.yaml
   ```

### Citation

BibTeX entry to be added.

### Acknowledgments

We thank the [PoinTr authors](https://github.com/yuxumin/PoinTr) for releasing their code. We adapted their framework, integrated the implementations of PointAttN, SymmCompletion, SnowFlakeNet, and so on. We added modules for part-conditioned reconstruction.
