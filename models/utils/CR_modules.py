import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.models.layers import trunc_normal_
from .arch_util import LayerNorm, Itv_concat, SAM, conv_block

class DW_Mlp(nn.Module):

    def __init__(self, dim, ffn_expansion_factor, bias, act_layer=nn.GELU, drop=0.):
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.fc1 = nn.Conv2d(dim, hidden_features, 1, 1, 0, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, 3, 1, 1, bias=True, groups=hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, dim, 1, 1, 0, bias=bias)
        self.drop = nn.Dropout(drop)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Key_Attention(nn.Module):

    def __init__(self, dim, dimkey, num_heads, bias,qk_scale=None,attn_drop=0.,proj_drop=0.):
        super(Key_Attention, self).__init__()
        self.num_heads = num_heads
        self.scale = qk_scale or dim ** -0.5
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.q = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=bias),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        )
        self.kv = nn.Linear(dimkey, dim*2)

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, key):
        b, c, h, w = x.shape

        q = self.q(x)
        kv = self.kv(key)
        k, v = kv.chunk(2, dim=2)

        q = rearrange(q, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        k = rearrange(k, 'b k (head c) -> b head k c', head=self.num_heads)
        v = rearrange(v, 'b k (head c) -> b head k c', head=self.num_heads)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v)

        out = rearrange(out, 'b head (h w) c -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        out = self.proj_drop(out)
        return out

def default_conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=(kernel_size // 2), bias=bias)

class Clean_route(nn.Module):
    def __init__(self,dim):
        super(Clean_route,self).__init__()
    def forward(self,img_degra,degra_map):
        return img_degra

class Denoise_route(nn.Module):
    def __init__(self,dim):
        super(Denoise_route,self).__init__()
        self.dim = dim
        self.noise = nn.Sequential(
            default_conv(dim, dim, 3),
            default_conv(dim, dim // 8, 3),
            nn.SELU(),
            default_conv(dim // 8, dim, 3),
            nn.SELU()
        )
    def forward(self,img_degra,degra_map):
        _, noise = torch.split(degra_map, (self.dim, self.dim), dim=1)
        noise = self.noise(noise)

        img_degra = noise+img_degra
        return img_degra

class Dedark_route(nn.Module):
    def __init__(self,dim):
        super(Dedark_route,self).__init__()
        self.dim = dim
        self.mul = nn.Sequential(
            default_conv(dim, dim, 3),
            default_conv(dim, dim // 8, 3),
            nn.SELU(),
            default_conv(dim // 8, dim, 3),
            nn.SELU()

        )
        self.add = nn.Sequential(
            default_conv(dim, dim, 3),
            default_conv(dim, dim // 8, 3),
            nn.SELU(),
            default_conv(dim // 8, dim, 3),
            nn.SELU()
        )

    def forward(self, img_degra, degra_map):
        mul, add = torch.split(degra_map, (self.dim, self.dim), dim=1)
        mul = self.mul(mul)
        add = self.add(add)
        img_degra = torch.mul(img_degra, mul) + add
        return img_degra

class Dehaze_route(nn.Module):
    def __init__(self,dim):
        super(Dehaze_route,self).__init__()
        self.dim = dim
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.a = nn.Sequential(
            default_conv(dim, dim // 8, 3),

            nn.SELU(),
            default_conv(dim // 8, dim, 3),

            nn.SELU()
        )
        self.t = nn.Sequential(
            default_conv(dim, dim, 3),
            default_conv(dim, dim // 8, 3),

            nn.SELU(),
            default_conv(dim // 8, dim, 3),

            nn.SELU()
        )

    def forward(self, img_degra, degra_map):
        t, a = torch.split(degra_map, (self.dim, self.dim), dim=1)
        a = self.a(self.avg_pool(a))
        t = self.t(t)

        img_degra = torch.mul(t, (img_degra - a)) + a
        return img_degra

def kernel2d_conv(feat_in, kernel, ksize):

    channels = feat_in.size(1)
    N, kernels, H, W = kernel.size()
    pad_sz = (ksize - 1) // 2

    feat_in = F.pad(feat_in, (pad_sz, pad_sz, pad_sz, pad_sz), mode="replicate")
    feat_in = feat_in.unfold(2, ksize, 1).unfold(3, ksize, 1)
    feat_in = feat_in.permute(0, 2, 3, 1, 5, 4).contiguous()
    feat_in = feat_in.reshape(N, H, W, channels, -1)

    kernel = kernel.permute(0, 2, 3, 1).reshape(N, H, W, channels, ksize, ksize)
    kernel = kernel.permute(0, 1, 2, 3, 5, 4).reshape(N, H, W, channels, -1)
    feat_out = torch.sum(feat_in * kernel, axis=-1)
    feat_out = feat_out.permute(0, 3, 1, 2).contiguous()
    return feat_out

class Deblur_route(nn.Module):
    def __init__(self,dim,kpn_sz=5):
        super(Deblur_route,self).__init__()
        self.kpn_sz = kpn_sz
        self.convolve = nn.Sequential(
            default_conv(dim*2, dim, 3),
            default_conv(dim, dim // 8, 3),
            nn.SELU(),
            default_conv(dim // 8, dim, 3),
            nn.SELU(),
            conv_block(dim, dim * (kpn_sz ** 2), kernel_size=1),
        )
    def forward(self,img_degra,degra_map):
        blur_kernel = self.convolve(degra_map)
        img_degra = kernel2d_conv(img_degra,blur_kernel,self.kpn_sz)
        return img_degra

class MultiScaleSharedExpert(nn.Module):
    def __init__(self, dim, scales=[3,5]):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, dim//8, k, padding=k//2, groups=dim//8),
                nn.Conv2d(dim//8, dim, 1),
                nn.SELU()
            ) for k in scales
        ])
        self.fusion = nn.Conv2d(dim*len(scales), dim, 1)

    def forward(self, x):
        feats = [branch(x) for branch in self.branches]
        return self.fusion(torch.cat(feats, dim=1)) + x

class FrequencyDomainExpert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.processor = nn.Sequential(
            nn.Conv2d(dim * 2, dim // 8, 3, padding=1),
            nn.SELU(),
            nn.Conv2d(dim // 8, dim * 2, 3, padding=1)
        )

    def forward(self, x):
        dtype = x.dtype
        with torch.cuda.amp.autocast(enabled=False):
            fft_feat = torch.fft.rfft2(x.float(), norm='ortho')
            real, imag = fft_feat.real, fft_feat.imag
            processed = self.processor(torch.cat([real, imag], dim=1))
            new_real, new_imag = torch.chunk(processed, 2, dim=1)
            restored = torch.fft.irfft2(torch.complex(new_real, new_imag), s=x.shape[-2:], norm='ortho')
        return restored.to(dtype=dtype) + x

class GlobalLocalExpert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim//8, 1),
            nn.SELU(),
            nn.Conv2d(dim//8, dim, 1),
            nn.Sigmoid()
        )
        self.local_branch = nn.Sequential(
            nn.Conv2d(dim, dim//8, 3, padding=1, groups=dim//8),
            nn.Conv2d(dim//8, dim, 1),
            nn.SELU()
        )

    def forward(self, x):
        return x * self.global_branch(x) + self.local_branch(x)

class DegraFeatureEnhancer(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.experts = nn.ModuleList([
            MultiScaleSharedExpert(dim),
            FrequencyDomainExpert(dim),
            GlobalLocalExpert(dim)
        ])

        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, len(self.experts), 1),
            nn.Softmax(dim=1)
        )

    def forward(self, x):

        expert_outputs = [expert(x) for expert in self.experts]
        expert_outputs = torch.stack(expert_outputs, dim=1)

        weights = self.gate(x).unsqueeze(-1)
        fused = (expert_outputs * weights).sum(dim=1)

        return fused + x

class ComRestorer3_1_Block(nn.Module):

    def __init__(self, dim, dimkey, num_heads, ffn_expansion_factor, bias, LayerNorm_type, principle=True, sam=False, degra_num=15, ops_type=5, pred=False):
        super(ComRestorer3_1_Block, self).__init__()
        self.norm = LayerNorm(dim, LayerNorm_type)
        self.ffn = DW_Mlp(dim, ffn_expansion_factor, bias)
        self.sam = sam
        self.principle = principle
        self.key_weighter = nn.Sequential(
            nn.Conv2d(dim, dim, 1, 1, 0),
            nn.Conv2d(dim, degra_num, 1, 1, 0),
            nn.Softmax(dim=1)
        )
        self.prompt_e = nn.Sequential(
            nn.Conv2d(dim, dim, 1, 1, 0),
            nn.Conv2d(dim, dim, 1, 1, 0),
        )
        self.Mix_extractor = Mix_Extractor1(dim, dimkey, num_heads, ffn_expansion_factor, bias, LayerNorm_type, sam,
                                            degra_num, ops_type, pred)

        self.Mix_restorer1 = Mix_Restorer(dim, LayerNorm_type, degra_num, ops_type, pred)
        self.Mix_restorer2 = Mix_Restorer(dim, LayerNorm_type, degra_num, ops_type, pred)
        self.Mix_restorer3 = Mix_Restorer(dim, LayerNorm_type, degra_num, ops_type, pred)

    def forward(self, im_degra, key, prompt, resize_img=None, degra_type=None):
        prompt = prompt.unsqueeze(dim=2).unsqueeze(dim=3)

        if degra_type is None:
            key0, key1, key2 = key.shape
            degra_key = key.reshape(key0, key1 * key2)
            key_weight = self.key_weighter(prompt)

            degra_key = key_weight.flatten(1) @ degra_key
            key = degra_key.reshape(-1, key1, key2)
            degra_type1 = None
            degra_type2 = None
            degra_type3 = None
        else:
            ds_num = len(degra_type.split('_'))

            if ds_num == 3:
                degra_type1 = degra_type.split('_')[0]
                degra_type2 = degra_type.split('_')[1]
                degra_type3 = degra_type.split('_')[2]
            elif ds_num == 2:
                degra_type1 = degra_type.split('_')[0]
                degra_type2 = degra_type.split('_')[1]
                degra_type3 = 'clean'
            elif ds_num == 1:
                degra_type1 = degra_type.split('_')[0]
                degra_type2 = 'clean'
                degra_type3 = 'clean'

        prompt_e = self.prompt_e(prompt)

        degra_map, img = self.Mix_extractor(im_degra, key, prompt_e, resize_img, degra_type)
        out1, pred1 = self.Mix_restorer1(im_degra,degra_map,prompt_e,degra_type1)
        out2, pred2 = self.Mix_restorer2(out1,degra_map,prompt_e,degra_type2)
        out3, pred3 = self.Mix_restorer3(out2,degra_map,prompt_e,degra_type3)
        out3 = out3 + self.ffn(self.norm(out3))

        return out1, out2, out3, pred1, pred2, pred3, img, key

class Mix_Extractor1(nn.Module):

    def __init__(self, dim, dimkey, num_heads, ffn_expansion_factor, bias, LayerNorm_type, sam=False, degra_num=15, ops_type=5, pred=False):
        super(Mix_Extractor1, self).__init__()
        self.normkey = nn.LayerNorm(dimkey, elementwise_affine=False)
        self.norm = LayerNorm(dim, LayerNorm_type)
        self.attn = Key_Attention(dim, dimkey, num_heads, bias)
        self.enhance_degra_features = DegraFeatureEnhancer(dim)
        self.sam = sam
        if sam:
            self.SAM = SAM(n_feat=dim, kernel_size=1, bias=bias)

    def forward(self, im_degra, key, prompt, resize_img=None, degra_type=None):
        degra_map, img = self.SAM(im_degra, resize_img)
        degra_map = self.attn(self.norm(degra_map), self.normkey(key))
        degra_map = self.enhance_degra_features(degra_map)
        return degra_map, img

class Mix_Restorer(nn.Module):

    def __init__(self, dim, LayerNorm_type, degra_num=15, ops_type=5, pred=False):
        super(Mix_Restorer, self).__init__()
        self.norm = LayerNorm(dim, LayerNorm_type)
        self.mlp_img = nn.Conv2d(dim, dim, 1, 1, 0)
        self.mlp_degra = nn.Conv2d(dim, dim, 1, 1, 0)
        self.deblur = Deblur_route(dim=dim)
        self.denoise = Denoise_route(dim=dim)
        self.dehaze = Dehaze_route(dim=dim)
        self.dedark = Dedark_route(dim=dim)
        self.clean = Clean_route(dim=dim)
        self.de_dict = {'denoise': self.denoise, 'dedark': self.dedark, 'deblur': self.deblur, 'dehaze': self.dehaze,
                        'clean': self.clean}
        self.flag = pred
        if pred:
            self.pred = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(dim, dim, 1, 1, 0),
                nn.Conv2d(dim, ops_type, 1, 1, 0),
                nn.Softmax(dim=1)
            )

    def forward(self, img, degra_map, prompt, degra_type=None):
        b, c, h, w = img.shape

        img = self.mlp_img(img)
        degra_map = self.mlp_degra(degra_map)
        degra_map = Itv_concat(img, degra_map)

        if degra_type is not None:
            pred = self.pred(img)
            fn = self.de_dict[degra_type]
            out = fn(img, degra_map)
            return out, pred
        else:

            pred = self.pred(img)
            weight_denoise = pred[:, 0, :, :].unsqueeze(-1)
            weight_dedark = pred[:, 1, :, :].unsqueeze(-1)
            weight_deblur = pred[:, 2, :, :].unsqueeze(-1)
            weight_dehaze = pred[:, 3, :, :].unsqueeze(-1)
            weight_clean = pred[:, 4, :, :].unsqueeze(-1)
            out_denoise = self.denoise(img, degra_map)
            out_dedark = self.dedark(img, degra_map)
            out_deblur = self.deblur(img, degra_map)
            out_dehaze = self.dehaze(img, degra_map)
            out_clean = self.clean(img, degra_map)
            out = weight_deblur * out_deblur + weight_denoise * out_denoise + weight_dehaze * out_dehaze + weight_dedark * out_dedark + weight_clean * out_clean

            return out, pred
