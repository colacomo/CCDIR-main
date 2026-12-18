import torch
import torch.nn as nn
from torchvision import models

class Vgg19(torch.nn.Module):
    def __init__(self, requires_grad=False, pretrained=True):
        super(Vgg19, self).__init__()
        if hasattr(models, 'VGG19_Weights'):
            vgg_pretrained_features = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None).features
        else:
            vgg_pretrained_features = models.vgg19(pretrained=pretrained).features
        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()
        self.slice4 = torch.nn.Sequential()
        self.slice5 = torch.nn.Sequential()
        for x in range(2):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(2, 7):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(7, 12):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(12, 21):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
        for x in range(21, 30):
            self.slice5.add_module(str(x), vgg_pretrained_features[x])
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, X):
        h_relu1 = self.slice1(X)
        h_relu2 = self.slice2(h_relu1)
        h_relu3 = self.slice3(h_relu2)
        h_relu4 = self.slice4(h_relu3)
        h_relu5 = self.slice5(h_relu4)
        return [h_relu1, h_relu2, h_relu3, h_relu4, h_relu5]

class MDContrast(nn.Module):
    def __init__(self, ablation=False, pretrained=True):

        super(MDContrast, self).__init__()
        self.vgg = Vgg19(pretrained=pretrained)
        self.l1 = nn.L1Loss()
        self.weights = [1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0]
        self.ab = ablation

    def forward(self, anchor, positive, negative, weight):

        anchor_vgg, positive_vgg, negative_vgg =\
            self.vgg(anchor), self.vgg(positive), self.vgg(negative)

        loss = 0

        for i in range(len(anchor_vgg)):

            d_ap = self.l1(anchor_vgg[i], positive_vgg[i].detach())

            if not self.ab:

                d_an = self.l1(anchor_vgg[i], negative_vgg[i].detach())

                contrastive = d_ap / ( d_an + 1e-7)
            else:
                contrastive = d_ap

            loss += self.weights[i] * contrastive

        return loss

class SDContrastnew(nn.Module):
    def __init__(self, ablation=False, pretrained=True):
        super(SDContrastnew, self).__init__()
        self.vgg = Vgg19(pretrained=pretrained)
        self.l1 = nn.L1Loss()
        self.weights = [1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0]
        self.ab = ablation

    def forward(self, output_img, output_mid_img, output_front_img, inp_img, inp_mid_img, inp_front_img, gt_img, weight):

        output_vgg, output_mid_vgg, output_front_vgg, inp_vgg, mid_vgg, front_vgg, gt_vgg =\
            self.vgg(output_img), self.vgg(output_mid_img), self.vgg(output_front_img), self.vgg(inp_img), self.vgg(inp_mid_img), self.vgg(inp_front_img), self.vgg(gt_img)

        loss = 0

        for i in range(len(output_vgg)):

            d_apoutput = self.l1(output_vgg[i], gt_vgg[i].detach())
            d_apfront = self.l1(output_front_vgg[i], front_vgg[i].detach())
            d_apmid = self.l1(output_mid_vgg[i], mid_vgg[i].detach())

            if not self.ab:

                d_an0 = self.l1(output_vgg[i], front_vgg[i].detach())
                d_an1 = self.l1(output_front_vgg[i], mid_vgg[i].detach())
                d_an2 = self.l1(output_mid_vgg[i], inp_vgg[i].detach())

                if d_an1 == d_apfront:

                    contrastive = d_apoutput / (d_an2 + 1e-7) + d_apfront / (d_an2 + 1e-7) + d_apmid / (d_an2 + 1e-7)

                elif d_an0 == d_apoutput:

                    contrastive = d_apoutput / (d_an1 + 1e-7) + d_apfront / (d_an1 + 1e-7) + d_apmid / (d_an2 + 1e-7)

                else:

                    contrastive = d_apoutput / (d_an0 + 1e-7) + d_apfront / (d_an1 + 1e-7) + d_apmid / (d_an2 + 1e-7)

            else:
                contrastive = d_apoutput + d_apfront + d_apmid

            loss += self.weights[i] * contrastive

        return loss
