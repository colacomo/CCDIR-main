import argparse
import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import DEGRADE_TYPES, DEGRADE_TYPE_MAPPING, PairLoader, write_img
from models import MODELS
from runtime import image_metrics, load_checkpoint, load_model_state, select_device

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate CCDIR on paired restoration images.')
    parser.add_argument('--model', choices=MODELS, default='CCDIR_d')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--save_dir', type=Path, default=Path('./saved_models'))
    parser.add_argument('--data_dir', type=Path, default=Path('./data'))
    parser.add_argument('--test_set', default='CDRS_Landsat/test')
    parser.add_argument('--exp', default='CDRS_Landsat')
    parser.add_argument('--result_dir', type=Path, default=Path('./results'))
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--degrade_types', nargs='+', choices=tuple(DEGRADE_TYPE_MAPPING), default=list(DEGRADE_TYPES))
    parser.add_argument('--routing', choices=('blind', 'known'), default='blind', help='known uses the supplied degradation label.')
    parser.add_argument('--lpips', action='store_true', help='Also compute LPIPS; requires lpips and AlexNet weights.')
    parser.add_argument('--no_save_images', action='store_true')
    return parser.parse_args(argv)

@torch.no_grad()
def evaluate(loader, network, device, result_dir, dtype, routing='blind', lpips_fn=None, save_images=True):
    result_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    network.eval()
    for batch in tqdm(loader, desc=dtype):
        source, target = batch['source'].to(device), batch['target'].to(device)
        inputs = source * 2 - 1
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        label = DEGRADE_TYPE_MAPPING[dtype] if routing == 'known' else None
        output = network(inputs, degra_type=label).clamp(-1, 1) * 0.5 + 0.5
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        row = {'filename': batch['filename'][0], **image_metrics(output, target), 'Time': elapsed}
        if lpips_fn is not None:
            row['LPIPS'] = lpips_fn(output * 2 - 1, target * 2 - 1).mean().item()
        rows.append(row)
        if save_images:
            image = output[0].cpu().permute(1, 2, 0).numpy()
            write_img(result_dir / 'imgs' / row['filename'], image)
    with (result_dir / 'results.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {'degrade_type': dtype, 'images': len(rows),
            **{key: sum(row[key] for row in rows) / len(rows) for key in rows[0] if key != 'filename'}}

def main(argv=None):
    args = parse_args(argv)
    if args.num_workers < 0:
        raise ValueError('num_workers must be nonnegative.')
    device = select_device(args.device)
    checkpoint_path = args.checkpoint or args.save_dir / args.exp / (args.model + '.pth')
    checkpoint = load_checkpoint(checkpoint_path)
    network = MODELS[args.model]().to(device)
    load_model_state(network, checkpoint)
    lpips_fn = None
    if args.lpips:
        import lpips
        lpips_fn = lpips.LPIPS(net='alex', spatial=True).to(device).eval()
    result_dir = args.result_dir / args.exp / args.model / args.routing
    summaries = []
    for dtype in args.degrade_types:
        dataset = PairLoader(args.data_dir / args.test_set, 'test', dtype)
        loader = DataLoader(dataset, batch_size=1, num_workers=args.num_workers, pin_memory=device.type == 'cuda')
        summary = evaluate(loader, network, device, result_dir / dtype, dtype, args.routing,
                           lpips_fn, not args.no_save_images)
        summaries.append(summary)
        print(summary)
    with (result_dir / 'metrics_results.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print('Results saved to {}'.format(result_dir))

if __name__ == '__main__':
    main()
