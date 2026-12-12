import io
import json
import os
import random
import sys
import zipfile

import numpy as np
import torch
import torch.utils.data as data

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
import data_transforms
from .io import IO
from .build import DATASETS
from utils.logger import *


POINT_FILE_EXTENSIONS = {'.npy', '.txt', '.pcd', '.ply'}


# References:
# - https://github.com/hzxie/GRNet/blob/master/utils/data_loaders.py

@DATASETS.register_module()
class PCN(data.Dataset):
    def __init__(self, config):
        self.partial_points_path = getattr(config, 'PARTIAL_POINTS_PATH', None)
        self.complete_points_path = getattr(config, 'COMPLETE_POINTS_PATH', None)
        self.category_file = config.CATEGORY_FILE_PATH
        self.category_vocab_path = getattr(config, 'CATEGORY_VOCAB_PATH', 'cfgs/category_vocab.json')
        self.part_vocab_path = getattr(config, 'PART_VOCAB_PATH', 'cfgs/part_vocab.json')
        self.pcn_path = getattr(config, 'PCN_PATH', None)
        self.npoints = config.N_POINTS
        self.subset = config.subset
        self.cars = config.CARS
        self.pad_token_id = 0
        self.category_token_offset = 1

        self.category_vocab = self._load_json_if_exists(self.category_vocab_path)
        self.part_vocab = self._load_json_if_exists(self.part_vocab_path)
        self.part_token_offset = self.category_token_offset + len(self.category_vocab)
        self.vocab_size = 1 + len(self.category_vocab) + len(self.part_vocab)
        self.max_token_len = 0
        self.category_name_to_key = {
            value["category_name"]: key for key, value in self.category_vocab.items()
        }
        self.part_name_to_key = {
            value["part_name"]: key for key, value in self.part_vocab.items()
        }

        self.structured_source = self._init_structured_source()
        if self.structured_source is not None:
            self.file_list = self._build_structured_file_list()
            self.max_token_len = max(len(sample['token_ids']) for sample in self.file_list)
            self.transforms = None
            print_log(
                'Complete collecting structured PCN files. Total files: %d' % len(self.file_list),
                logger='PCNDATASET'
            )
            return

        self.dataset_categories = []
        with open(self.category_file) as f:
            self.dataset_categories = json.loads(f.read())
            if config.CARS:
                self.dataset_categories = [dc for dc in self.dataset_categories if dc['taxonomy_id'] == '02958343']

        self.n_renderings = 8 if self.subset == 'train' else 1
        self.file_list = self._get_file_list(self.subset, self.n_renderings)
        self.transforms = self._get_transforms(self.subset)

    def _load_json_if_exists(self, path):
        if not path or not os.path.isfile(path):
            return {}
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _init_structured_source(self):
        if not self.pcn_path:
            return None

        split_root = os.path.join(self.pcn_path, self.subset)
        partial_source = self._resolve_point_source(
            [
                os.path.join(split_root, 'partial', 'partial'),
                os.path.join(split_root, 'partial'),
            ],
            os.path.join(split_root, 'partial.zip')
        )
        complete_source = self._resolve_point_source(
            [
                os.path.join(split_root, 'complete', 'complete'),
                os.path.join(split_root, 'complete'),
            ],
            os.path.join(split_root, 'complete.zip')
        )
        if partial_source is None or complete_source is None:
            return None

        complete_index = self._build_stem_index(complete_source)
        partial_index = self._build_stem_index(partial_source)
        if not complete_index or not partial_index:
            return None

        return {
            'partial': partial_source,
            'complete': complete_source,
            'partial_index': partial_index,
            'complete_index': complete_index,
        }

    def _resolve_point_source(self, dir_candidates, zip_path):
        for directory in dir_candidates:
            if not os.path.isdir(directory):
                continue
            file_names = [
                file_name for file_name in os.listdir(directory)
                if os.path.isfile(os.path.join(directory, file_name))
                and os.path.splitext(file_name)[1].lower() in POINT_FILE_EXTENSIONS
            ]
            if file_names:
                return {'kind': 'dir', 'root': directory}

        if os.path.isfile(zip_path):
            return {'kind': 'zip', 'root': zip_path}
        return None

    def _list_source_files(self, source):
        if source['kind'] == 'dir':
            return [
                file_name for file_name in os.listdir(source['root'])
                if os.path.isfile(os.path.join(source['root'], file_name))
                and os.path.splitext(file_name)[1].lower() in POINT_FILE_EXTENSIONS
            ]

        with zipfile.ZipFile(source['root'], 'r') as zf:
            return [
                name for name in zf.namelist()
                if not name.endswith('/')
                and os.path.splitext(name)[1].lower() in POINT_FILE_EXTENSIONS
            ]

    def _build_stem_index(self, source):
        stem_index = {}
        for rel_path in self._list_source_files(source):
            stem = os.path.splitext(os.path.basename(rel_path))[0]
            stem_index[stem] = rel_path
        return stem_index

    def _build_structured_file_list(self):
        file_list = []
        complete_entries = self.structured_source['complete_index']
        partial_entries = self.structured_source['partial_index']

        for object_id, complete_rel_path in sorted(complete_entries.items()):
            parts = object_id.split('_')
            if len(parts) < 4:
                continue

            try:
                gt_length = int(parts[2])
            except ValueError:
                continue

            taxonomy_id = self.category_name_to_key.get(parts[0], parts[0])
            model_id = parts[1]
            partial_rel_path = partial_entries.get(model_id)
            if partial_rel_path is None:
                continue
            if self.category_vocab and taxonomy_id not in self.category_vocab:
                continue
            if self.cars and taxonomy_id != '02958343':
                continue

            file_list.append({
                'taxonomy_id': taxonomy_id,
                'model_id': model_id,
                'object_id': object_id,
                'partial_path': partial_rel_path,
                'gt_path': complete_rel_path,
                'token_ids': self._build_object_tokens(object_id),
                'gt_length': gt_length,
            })

        if not file_list:
            raise RuntimeError(
                'No structured PCN samples were found. Check PCN_PATH, split folders, and vocab files.'
            )
        return file_list

    def _build_object_tokens(self, object_id):
        if not self.category_vocab or not self.part_vocab:
            return [self.pad_token_id]

        parts = object_id.split('_')
        category_key = self.category_name_to_key.get(parts[0], parts[0])
        if category_key not in self.category_vocab:
            raise KeyError(f"Category id '{category_key}' from {object_id} is not in category_vocab.")

        tokens = [
            self.category_token_offset + int(self.category_vocab[category_key]["category_id"])
        ]
        for part_key in parts[3:]:
            part_key = self.part_name_to_key.get(part_key, part_key)
            if part_key not in self.part_vocab:
                raise KeyError(f"Part id '{part_key}' from {object_id} is not in part_vocab.")
            tokens.append(self.part_token_offset + int(self.part_vocab[part_key]["part_id"]))
        return tokens

    def _pad_tokens(self, tokens):
        padded = tokens + [self.pad_token_id] * (self.max_token_len - len(tokens))
        return torch.tensor(padded, dtype=torch.long)

    def _read_point_from_source(self, source, rel_path):
        if source['kind'] == 'dir':
            return IO.get(os.path.join(source['root'], rel_path)).astype(np.float32)[:, :3]

        ext = os.path.splitext(rel_path)[1].lower()
        with zipfile.ZipFile(source['root'], 'r') as zf:
            raw = zf.read(rel_path)

        if ext == '.npy':
            points = np.load(io.BytesIO(raw))
        elif ext == '.txt':
            points = np.loadtxt(io.StringIO(raw.decode('utf-8')))
        else:
            raise ValueError(f"Zip source only supports .npy/.txt point clouds, got: {rel_path}")
        return points.astype(np.float32)[:, :3]

    def _upsample_points(self, points, n_points):
        curr = points.shape[0]
        need = n_points - curr
        if need < 0:
            return points[np.random.permutation(curr)[:n_points]]

        while curr <= need:
            points = np.tile(points, (2, 1))
            need -= curr
            curr *= 2

        choice = np.random.permutation(curr)[:need]
        return np.concatenate((points, points[choice]), axis=0)

    def _pad_complete_points(self, points):
        original_count = points.shape[0]
        if original_count <= 0:
            raise ValueError('Complete point cloud is empty.')
        if original_count >= self.npoints:
            return points[:self.npoints], min(original_count, self.npoints)

        padding = np.repeat(points[-1:, :3], self.npoints - original_count, axis=0)
        return np.concatenate([points, padding], axis=0), original_count

    def _get_transforms(self, subset):
        if subset == 'train':
            return data_transforms.Compose([{
                'callback': 'RandomSamplePoints',
                'parameters': {
                    'n_points': 2048
                },
                'objects': ['partial']
            }, {
                'callback': 'RandomMirrorPoints',
                'objects': ['partial', 'gt']
            }, {
                'callback': 'ToTensor',
                'objects': ['partial', 'gt']
            }])
        else:
            return data_transforms.Compose([{
                'callback': 'RandomSamplePoints',
                'parameters': {
                    'n_points': 2048
                },
                'objects': ['partial']
            }, {
                'callback': 'ToTensor',
                'objects': ['partial', 'gt']
            }])

    def _get_file_list(self, subset, n_renderings=1):
        """Prepare file list for the dataset"""
        if not self.partial_points_path or not self.complete_points_path:
            raise ValueError(
                'PARTIAL_POINTS_PATH and COMPLETE_POINTS_PATH are required only for legacy PCN mode. '
                'Structured PCN loading failed; check PCN_PATH and split folders.'
            )
        file_list = []

        for dc in self.dataset_categories:
            print_log('Collecting files of Taxonomy [ID=%s, Name=%s]' % (dc['taxonomy_id'], dc['taxonomy_name']), logger='PCNDATASET')
            samples = dc[subset]

            for s in samples:
                file_list.append({
                    'taxonomy_id': dc['taxonomy_id'],
                    'model_id': s,
                    'partial_path': [
                        self.partial_points_path % (subset, dc['taxonomy_id'], s, i)
                        for i in range(n_renderings)
                    ],
                    'gt_path': self.complete_points_path % (subset, dc['taxonomy_id'], s),
                })

        print_log('Complete collecting files of the dataset. Total files: %d' % len(file_list), logger='PCNDATASET')
        return file_list

    def __getitem__(self, idx):
        sample = self.file_list[idx]

        if self.structured_source is not None:
            partial = self._read_point_from_source(self.structured_source['partial'], sample['partial_path'])
            partial = self._upsample_points(partial, 2048)
            gt = self._read_point_from_source(self.structured_source['complete'], sample['gt_path'])
            gt, _ = self._pad_complete_points(gt)

            data_dict = {'partial': partial, 'gt': gt}
            if self.subset == 'train':
                data_dict = data_transforms.Compose([{
                    'callback': 'RandomMirrorPoints',
                    'objects': ['partial', 'gt']
                }, {
                    'callback': 'ToTensor',
                    'objects': ['partial', 'gt']
                }])(data_dict)
            else:
                data_dict = data_transforms.Compose([{
                    'callback': 'ToTensor',
                    'objects': ['partial', 'gt']
                }])(data_dict)

            return (
                sample['taxonomy_id'],
                sample['model_id'],
                (data_dict['partial'], data_dict['gt'], self._pad_tokens(sample['token_ids']), sample['gt_length'])
            )

        data_dict = {}
        rand_idx = random.randint(0, self.n_renderings - 1) if self.subset == 'train' else 0

        for ri in ['partial', 'gt']:
            file_path = sample['%s_path' % ri]
            if type(file_path) == list:
                file_path = file_path[rand_idx]
            data_dict[ri] = IO.get(file_path).astype(np.float32)

        assert data_dict['gt'].shape[0] == self.npoints

        if self.transforms is not None:
            data_dict = self.transforms(data_dict)

        return sample['taxonomy_id'], sample['model_id'], (data_dict['partial'], data_dict['gt'])

    def __len__(self):
        return len(self.file_list)


@DATASETS.register_module()
class PCNv2(PCN):
    def _get_transforms(self, subset):
        if subset == 'train':
            return data_transforms.Compose([{
                'callback': 'UpSamplePoints',
                'parameters': {
                    'n_points': 2048
                },
                'objects': ['partial']
            }, {
                'callback': 'RandomMirrorPoints',
                'objects': ['partial', 'gt']
            }, {
                'callback': 'ToTensor',
                'objects': ['partial', 'gt']
            }])
        else:
            return data_transforms.Compose([{
                'callback': 'UpSamplePoints',
                'parameters': {
                    'n_points': 2048
                },
                'objects': ['partial']
            }, {
                'callback': 'ToTensor',
                'objects': ['partial', 'gt']
            }])
