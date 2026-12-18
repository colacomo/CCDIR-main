import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm

from dataset import DEGRADE_TYPES, DEGRADE_TYPE_MAPPING, MixedDegradeLoader, PairLoader
from models import MODELS
from runtime import image_metrics, load_checkpoint, load_model_state, seed_everything, select_device
from utils_basic import AverageMeter, CosineScheduler

def generate_degraded_labels(degrade_type, batch_size, device, smoothing=0.01):
    classes = {'denoise': 0, 'dedark': 1, 'deblur': 2, 'dehaze': 3, 'clean': 4}
    steps = DEGRADE_TYPE_MAPPING[degrade_type].split('_')
    steps += ['clean'] * (3 - len(steps))
    labels = []
    for step in steps:
        label = torch.full((batch_size, 5), smoothing / 4, device=device)
        label[:, classes[step]] = 1 - smoothing
        labels.append(label)
    return labels

def train(train_loader, network, optimizer, scaler, epoch, device, use_mp=False,
          frozen_bn=False, max_steps=None):
    network.eval() if frozen_bn else network.train()
    meters = {key: AverageMeter() for key in ('loss', 'SDCL', 'MDCL')}
    for step, batch in enumerate(tqdm(train_loader, desc='Epoch {}'.format(epoch))):
        if max_steps is not None and step >= max_steps:
            break
        clean, low_quality, mid, front = [batch[key].to(device) * 2 - 1
                                           for key in ('clean', 'low_quality', 'mid', 'front')]
        dtype = batch['degrade_type']
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=use_mp):
            output = network(inp_img=low_quality, inp_mid_img=mid, inp_front_img=front,
                             degra_type=DEGRADE_TYPE_MAPPING[dtype], gt=clean, epoch=epoch)
            loss = F.l1_loss(output[0], clean) + output[1]
            loss = loss + 0.05 * (output[2] if epoch <= 350 else output[3])
            if epoch <= 350:
                labels = generate_degraded_labels(dtype, clean.shape[0], device)
                predictions = [prediction.float().reshape(clean.shape[0], 5) for prediction in output[4:7]]
                classification = sum(-(label * prediction.clamp_min(1e-8).log()).sum(dim=1).mean()
                                     for label, prediction in zip(labels, predictions))
                loss = loss + 0.01 * classification
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite loss at epoch {}, batch {}.'.format(epoch, step))
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        for key, value in zip(meters, (loss, output[2], output[3])):
            meters[key].update(value.detach().item(), clean.shape[0])
    return {key: meter.avg for key, meter in meters.items()}

@torch.no_grad()
def valid(loader, network, device):
    network.eval()
    meters = {key: AverageMeter() for key in ('PSNR', 'SSIM')}
    for batch in loader:
        source, target = batch['source'].to(device), batch['target'].to(device)
        output = network(source * 2 - 1).clamp(-1, 1) * 0.5 + 0.5
        values = image_metrics(output, target)
        for key, meter in meters.items():
            meter.update(values[key])
    return {key: meter.avg for key, meter in meters.items()}

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Train CCDIR with sequential degradation supervision.')
    parser.add_argument('--model', choices=MODELS, default='CCDIR_d')
    parser.add_argument('--data_dir', default='./data')
    parser.add_argument('--train_set', default='CDRS_Landsat/train')
    parser.add_argument('--val_set', default='CDRS_Landsat/val')
    parser.add_argument('--exp', default='CDRS_Landsat')
    parser.add_argument('--config_dir', type=Path, default=Path(__file__).parent / 'configs')
    parser.add_argument('--save_dir', type=Path, default=Path('./saved_models'))
    parser.add_argument('--log_dir', type=Path, default=Path('./logs'))
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda or cuda:N')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--degrade_types', nargs='+', choices=DEGRADE_TYPES, default=list(DEGRADE_TYPES))
    parser.add_argument('--use_mp', action='store_true')
    parser.add_argument('--tensorboard', action='store_true')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, help='Final epoch index (the original schedule starts at zero).')
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--patch_size', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--num_iter', type=int, help='Training image budget per epoch.')
    parser.add_argument('--eval_freq', type=int, help='Set to zero to skip validation.')
    parser.add_argument('--val_samples', type=int, default=50, help='Random samples per type; zero uses all images.')
    parser.add_argument('--max_steps', type=int, help='Limit batches per epoch for a smoke check.')
    parser.add_argument('--no_pretrained_vgg', action='store_true', help='Use random VGG weights for offline smoke checks only.')
    return parser.parse_args(argv)

def main(argv=None):
    args = parse_args(argv)
    if args.num_workers < 0 or args.val_samples < 0 or (args.max_steps is not None and args.max_steps <= 0):
        raise ValueError('Worker count and validation sample count must be nonnegative; max_steps must be positive.')
    seed_everything(args.seed)
    device = select_device(args.device)
    cv_config = args.config_dir / args.exp
    with (cv_config / 'base.json').open(encoding='utf-8') as handle:
        base = json.load(handle)
    with (cv_config / ('model_{}.json'.format(args.model.split('_')[-1]))).open(encoding='utf-8') as handle:
        model_config = json.load(handle)
    for key in ('epochs', 'num_iter', 'eval_freq'):
        if getattr(args, key) is not None:
            base[key] = getattr(args, key)
    if args.patch_size is not None:
        base['t_patch_size'] = args.patch_size
    for key in ('batch_size', 'lr'):
        if getattr(args, key) is not None:
            model_config[key] = getattr(args, key)
    if base['t_patch_size'] < 64 or base['t_patch_size'] % 4:
        raise ValueError('Training patch_size must be a multiple of four and at least 64 for VGG features.')
    if base['epochs'] < 0 or base['eval_freq'] < 0 or model_config['lr'] <= 0:
        raise ValueError('Epoch index and evaluation frequency must be nonnegative; lr must be positive.')
    use_mp = args.use_mp and device.type == 'cuda'
    train_loader = MixedDegradeLoader(
        Path(args.data_dir) / args.train_set, args.degrade_types,
        batch_size=model_config['batch_size'], size=base['t_patch_size'],
        edge_decay=base['edge_decay'], data_augment=base['data_augment'],
        cache_memory=base['cache_memory'], num_workers=args.num_workers,
        pin_memory=device.type == 'cuda', num_iters=base['num_iter'],
        max_samples_per_type=max(1, 128 // model_config['batch_size']))
    val_loaders = {}
    if base['eval_freq']:
        for dtype in args.degrade_types:
            dataset = PairLoader(Path(args.data_dir) / args.val_set, base['valid_mode'], dtype, base['v_patch_size'])
            sampler = RandomSampler(dataset, num_samples=args.val_samples) if args.val_samples else None
            val_loaders[dtype] = DataLoader(dataset, batch_size=1, sampler=sampler,
                                            num_workers=args.num_workers, pin_memory=device.type == 'cuda')
    network = MODELS[args.model](training_losses=True, pretrained_vgg=not args.no_pretrained_vgg).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=model_config['lr'], weight_decay=base['weight_decay'])
    schedule_epochs = max(1, base['epochs'])
    lr_scheduler = CosineScheduler(optimizer, 'lr', schedule_epochs, model_config['lr'] * 1e-2,
                                   base['warmup_epochs'], base['const_epochs'])
    wd_scheduler = CosineScheduler(optimizer, 'weight_decay', schedule_epochs)
    scaler = GradScaler(enabled=use_mp)
    start_epoch, best_psnr = 0, float('-inf')
    if args.resume:
        checkpoint = load_checkpoint(args.resume)
        load_model_state(network, checkpoint)
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        wd_scheduler.load_state_dict(checkpoint['wd_scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        start_epoch, best_psnr = checkpoint['cur_epoch'], checkpoint['best_psnr']
    save_dir = args.save_dir / args.exp
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / 'run_config.json').write_text(json.dumps(
        {'arguments': vars(args), 'base': base, 'model': model_config}, default=str, indent=2), encoding='utf-8')
    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(args.log_dir / args.exp / args.model))
    print('Model: {}; device: {}; epochs: {}..{}'.format(args.model, device, start_epoch, base['epochs']))
    try:
        for epoch in range(start_epoch, base['epochs'] + 1):
            losses = train(train_loader, network, optimizer, scaler, epoch, device, use_mp,
                           epoch > base['epochs'] - base['frozen_epochs'], args.max_steps)
            lr_scheduler.step(epoch + 1)
            wd_scheduler.step(epoch + 1)
            print('Epoch {}: {}'.format(epoch, losses))
            if writer:
                for key, value in losses.items():
                    writer.add_scalar('train/' + key, value, epoch)
            improved = False
            if val_loaders and epoch % base['eval_freq'] == 0:
                values = {dtype: valid(loader, network, device) for dtype, loader in val_loaders.items()}
                average_psnr = sum(value['PSNR'] for value in values.values()) / len(values)
                improved = average_psnr > best_psnr
                best_psnr = max(best_psnr, average_psnr)
                print('Validation: {}; mean PSNR={:.4f}'.format(values, average_psnr))
                if writer:
                    writer.add_scalar('valid/PSNR', average_psnr, epoch)
            checkpoint = {'cur_epoch': epoch + 1, 'best_psnr': best_psnr, 'model': args.model,
                          'state_dict': network.state_dict(), 'optimizer': optimizer.state_dict(),
                          'lr_scheduler': lr_scheduler.state_dict(), 'wd_scheduler': wd_scheduler.state_dict(),
                          'scaler': scaler.state_dict()}
            torch.save(checkpoint, str(save_dir / (args.model + '_latest.pth')))
            if improved:
                torch.save(checkpoint, str(save_dir / (args.model + '.pth')))
    finally:
        if writer:
            writer.close()

if __name__ == '__main__':
    main()
