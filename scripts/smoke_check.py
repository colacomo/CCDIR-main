from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    from dataset import DEGRADE_TYPES, DEGRADE_TYPE_MAPPING, MixedDegradeLoader, PairLoader, write_img
    from models import MODELS
    from runtime import load_model_state
    from train import generate_degraded_labels, train, valid
    from test import evaluate
    from torch.cuda.amp import GradScaler
    from torch.utils.data import DataLoader

    torch.set_num_threads(2)
    torch.manual_seed(7)
    np.random.seed(7)
    device = torch.device('cpu')
    with tempfile.TemporaryDirectory(prefix='ccdir_smoke_') as temporary:
        root = Path(temporary)
        clean = np.random.rand(68, 72, 3).astype(np.float32)
        write_img(root / 'clean' / 'sample.png', clean)
        for dtype in DEGRADE_TYPES:
            for level in range(len(dtype.split('_'))):
                write_img(root / dtype / str(level) / 'sample.png', clean * (0.9 - level * 0.1))
        loader = MixedDegradeLoader(root, batch_size=1, size=64, num_iters=len(DEGRADE_TYPES),
                                    num_workers=0, max_samples_per_type=1)
        batches = list(loader)
        assert len(batches) == len(DEGRADE_TYPES)
        assert [b['degrade_type'] for b in batches] == list(DEGRADE_TYPES)
        assert all(b['low_quality'].shape == (1, 3, 64, 64) for b in batches)
        for batch in batches:
            labels = generate_degraded_labels(batch['degrade_type'], 1, device)
            assert all(torch.allclose(label.sum(1), torch.ones(1)) for label in labels)
        print('PASS: all 14 dataset sequences, synchronized crops, labels and sample budget', flush=True)
        model = MODELS['CCDIR_t'](training_losses=True, pretrained_vgg=False).to(device)
        model.eval()
        image = torch.rand(1, 3, 35, 39) * 2 - 1
        with torch.no_grad():
            blind = model(image)
            assert blind.shape == image.shape and torch.isfinite(blind).all()
            for dtype in DEGRADE_TYPES:
                known = model(image, degra_type=DEGRADE_TYPE_MAPPING[dtype])
                assert known.shape == image.shape and torch.isfinite(known).all()
            paired = model(image.repeat(2, 1, 1, 1))
            assert paired.shape == (2, 3, 35, 39)
        print('PASS: blind and all 14 known routes, odd image size, batch sizes one and two', flush=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = GradScaler(enabled=False)
        for epoch in (0, 351):
            for dtype in ('blur', 'haze_noise', 'haze_dark_noise'):
                batch = batches[list(DEGRADE_TYPES).index(dtype)]
                losses = train([batch], model, optimizer, scaler, epoch, device, max_steps=1)
                assert np.isfinite(losses['loss'])
                assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            print('PASS: forward, original losses, backward and optimizer step at epoch {}'.format(epoch), flush=True)
        state = {'state_dict': {'module.' + k: v for k, v in model.state_dict().items()}}
        inference = MODELS['CCDIR_t']().eval()
        load_model_state(inference, state)
        with torch.no_grad():
            model.eval()
            assert torch.allclose(model(image), inference(image), atol=1e-5)
        print('PASS: legacy module-prefixed checkpoint and training-to-inference weight loading', flush=True)
        dataset = PairLoader(root, 'test', 'haze_noise')
        validation = valid(DataLoader(dataset, batch_size=1), inference, device)
        assert np.isfinite(validation['PSNR']) and np.isfinite(validation['SSIM'])
        summary = evaluate(DataLoader(dataset, batch_size=1), inference, device, root / 'results', 'haze_noise')
        assert summary['images'] == 1
        assert (root / 'results' / 'results.csv').is_file()
        assert (root / 'results' / 'imgs' / 'sample.png').is_file()
        print('PASS: validation metrics, test metrics, image output and CSV output', flush=True)
    print('All CPU smoke checks passed. VGG weights and sample images were synthetic.', flush=True)

if __name__ == '__main__':
    main()
