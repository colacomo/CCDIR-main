import math
import random
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import DataLoader, Dataset

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
DEGRADE_TYPE_MAPPING = {
    'blur': 'deblur', 'noise': 'denoise', 'haze': 'dehaze', 'dark': 'dedark',
    'haze_noise': 'denoise_dehaze', 'haze_blur': 'deblur_dehaze',
    'dark_noise': 'denoise_dedark', 'blur_dark': 'dedark_deblur',
    'blur_noise': 'denoise_deblur', 'haze_dark': 'dedark_dehaze',
    'haze_dark_noise': 'denoise_dedark_dehaze',
    'haze_blur_dark': 'dedark_deblur_dehaze',
    'haze_blur_noise': 'denoise_deblur_dehaze',
    'blur_dark_noise': 'denoise_dedark_deblur', 'clean': 'clean',
}
DEGRADE_TYPES = tuple(k for k in DEGRADE_TYPE_MAPPING if k != 'clean')

def read_img(filename):
    filename = Path(filename)
    image = cv2.imdecode(np.fromfile(str(filename), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Cannot read image: {}'.format(filename))
    return image[:, :, ::-1].astype(np.float32) / 255.0

def write_img(filename, image):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    image = np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)
    ok, encoded = cv2.imencode(filename.suffix, image[:, :, ::-1])
    if not ok:
        raise OSError('Cannot encode image: {}'.format(filename))
    encoded.tofile(str(filename))

def transform_images(images, mode, size, edge_decay, data_augment):
    h, w = images[0].shape[:2]
    if any(image.shape != images[0].shape for image in images):
        raise ValueError('Paired images must have identical RGB shapes.')
    if mode in ('train', 'valid'):
        if size <= 0 or min(h, w) < size:
            raise ValueError('Crop size {} exceeds image size {}x{}.'.format(size, h, w))
        if mode == 'train':
            top = random.choice((0, h - size)) if random.random() < size / h * edge_decay else random.randint(0, h - size)
            left = random.choice((0, w - size)) if random.random() < size / w * edge_decay else random.randint(0, w - size)
        else:
            top, left = (h - size) // 2, (w - size) // 2
        images = [image[top:top + size, left:left + size] for image in images]
    if mode == 'train' and data_augment:
        if random.randint(0, 1):
            images = [np.flip(image, axis=1) for image in images]
        rotations = random.randint(0, 3)
        images = [np.rot90(image, rotations, (0, 1)) for image in images]
    return [image.transpose(2, 0, 1).copy() for image in images]

class PairLoader(Dataset):
    def __init__(self, root_dir, mode, degrade_type, size=256, edge_decay=0,
                 data_augment=True, cache_memory=False):
        if mode not in ('train', 'valid', 'test'):
            raise ValueError('Unknown dataset mode: {}'.format(mode))
        if degrade_type not in DEGRADE_TYPE_MAPPING:
            raise ValueError('Unknown degradation type: {}'.format(degrade_type))
        self.root_dir = Path(root_dir)
        self.mode, self.degrade_type = mode, degrade_type
        self.size, self.edge_decay = size, edge_decay
        self.data_augment, self.cache_memory = data_augment, cache_memory
        self.cache = {}
        self.names = sorted(p.name for p in (self.root_dir / 'clean').iterdir()
                            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not self.names:
            raise ValueError('No clean images found in {}'.format(self.root_dir / 'clean'))
        self.levels = len(degrade_type.split('_'))
        self.required_folders = ['clean', '{}/{}'.format(degrade_type, self.levels - 1)] if degrade_type != 'clean' else ['clean']
        self.validate_files()

    def validate_files(self):
        for folder in self.required_folders:
            for name in self.names:
                filename = self.root_dir / folder / name
                if not filename.is_file():
                    raise FileNotFoundError('Missing paired image: {}'.format(filename))

    def load(self, folder, name):
        filename = self.root_dir / folder / name
        if filename not in self.cache:
            image = read_img(filename)
            if self.cache_memory:
                self.cache[filename] = image
            return image
        return self.cache[filename]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        folder = 'clean' if self.degrade_type == 'clean' else '{}/{}'.format(self.degrade_type, self.levels - 1)
        source, target = transform_images(
            [self.load(folder, name), self.load('clean', name)], self.mode,
            self.size, self.edge_decay, self.data_augment)
        return {'source': source, 'target': target, 'filename': name, 'degrade_type': self.degrade_type}

class PairLoaderSeq(PairLoader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.degrade_type == 'clean':
            raise ValueError('Sequence training requires a degraded image.')
        self.required_folders = ['clean'] + ['{}/{}'.format(self.degrade_type, i) for i in range(self.levels)]
        self.validate_files()

    def __getitem__(self, index):
        name = self.names[index]
        clean = self.load('clean', name)
        sequence = [self.load('{}/{}'.format(self.degrade_type, i), name) for i in range(self.levels)]
        low_quality = sequence[-1]
        mid = sequence[-2] if self.levels >= 2 else clean
        front = sequence[-3] if self.levels >= 3 else clean
        clean, low_quality, mid, front = transform_images(
            [clean, low_quality, mid, front], self.mode, self.size, self.edge_decay, self.data_augment)
        return {'clean': clean, 'low_quality': low_quality, 'mid': mid, 'front': front,
                'filename': name, 'degrade_type': self.degrade_type}

class MixedDegradeLoader:
    def __init__(self, root_dir, degrade_types=DEGRADE_TYPES, batch_size=8, size=128,
                 edge_decay=0, data_augment=True, cache_memory=False, num_workers=0,
                 pin_memory=False, max_samples_per_type=1, num_iters=1792):
        if batch_size <= 0 or num_iters <= 0 or max_samples_per_type <= 0:
            raise ValueError('Batch size, sample budget and batches per type must be positive.')
        if not degrade_types:
            raise ValueError('At least one degradation type is required.')
        self.batch_size, self.num_iters = batch_size, num_iters
        self.max_samples_per_type = max_samples_per_type
        self.sub_loaders = {}
        for dtype in degrade_types:
            dataset = PairLoaderSeq(root_dir, 'train', dtype, size, edge_decay, data_augment, cache_memory)
            if len(dataset) < batch_size:
                raise ValueError('{} has fewer images than batch_size={}.'.format(dtype, batch_size))
            self.sub_loaders[dtype] = DataLoader(
                dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                pin_memory=pin_memory, drop_last=True, persistent_workers=num_workers > 0)

    def __len__(self):
        return math.ceil(self.num_iters / self.batch_size)

    def __iter__(self):
        batches = 0
        while batches < len(self):
            for dtype, loader in self.sub_loaders.items():
                for index, batch in enumerate(loader):
                    if index >= self.max_samples_per_type:
                        break
                    batch['degrade_type'] = dtype
                    yield batch
                    batches += 1
                    if batches >= len(self):
                        return
