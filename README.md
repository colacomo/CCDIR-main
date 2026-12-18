# CCDIR

Source code of ”CCDIR: Hierarchical MoE for Remote Sensing Image Restoration with Cascade Complex Degradations”

## Included files

```text
CCDIR-main/
  train.py                       Training and validation
  test.py                        Paired evaluation and image export
  dataset.py                     Paired and sequential degradation loaders
  runtime.py                     Device, checkpoint and metric helpers
  ContrastLoss.py                 VGG19, SDContrastnew and MDContrast
  SSIM_method.py                 Gaussian-window SSIM
  utils_basic.py                 Average meter and cosine scheduler
  models/
    CCDIR.py                     CCDIR_t / CCDIR_s / CCDIR_d
    utils/CR_modules.py          Compound restoration and expert routes
    utils/arch_util.py           Required normalization, convolution and SAM
  configs/CDRS_Landsat/            Original base and t/s/d configurations
  scripts/smoke_check.py          Synthetic CPU integration check
  requirements.txt
```


## Environment

Use Python 3.8 or newer. A CUDA-enabled PyTorch installation is recommended for
training; CPU execution is supported for checks and small inference jobs. Install
the matching PyTorch and torchvision builds for your machine, then run:

```bash
python -m pip install -r requirements.txt
```

Optional features:

```bash
python -m pip install tensorboard   # train.py --tensorboard
python -m pip install lpips         # test.py --lpips
```


## Dataset layout


```text
data/CDRS_Landsat/
  train/
    clean/scene001.png
    blur/0/scene001.png
    noise/0/scene001.png
    haze/0/scene001.png
    dark/0/scene001.png
    haze_noise/0/scene001.png
    haze_noise/1/scene001.png
    haze_dark_noise/0/scene001.png
    haze_dark_noise/1/scene001.png
    haze_dark_noise/2/scene001.png
    ...
  val/                           Same layout
  test/                          Same layout
```

All 14 degradation types are enabled by default:

```text
blur, noise, haze, dark,
haze_noise, haze_blur, dark_noise, blur_dark, blur_noise, haze_dark,
haze_dark_noise, haze_blur_dark, haze_blur_noise, blur_dark_noise
```

## Training

Run commands from this directory:

```bash
python train.py --model CCDIR_d --data_dir ./data --device cuda:0
```



Use `--tensorboard` to enable event logging. Training saves:

- `saved_models/CDRS_Landsat/CCDIR_d_latest.pth` after every epoch.
- `saved_models/CDRS_Landsat/CCDIR_d.pth` when mean validation PSNR improves.
- `saved_models/CDRS_Landsat/run_config.json` with the resolved configuration.

Resume explicitly:

```bash
python train.py --model CCDIR_d --resume ./saved_models/CDRS_Landsat/CCDIR_d_latest.pth --device cuda:0
```

## Testing

```bash
python test.py --model CCDIR_d --checkpoint ./saved_models/CDRS_Landsat/CCDIR_d.pth --data_dir ./data --test_set CDRS_Landsat/test --device cuda:0
```
