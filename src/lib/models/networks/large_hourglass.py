# ------------------------------------------------------------------------------
# This code is base on 
# CornerNet (https://github.com/princeton-vl/CornerNet)
# Copyright (c) 2018, University of Michigan
# Licensed under the BSD 3-Clause License
# ------------------------------------------------------------------------------


from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np
import torch
import torch.nn as nn
import os
import scipy.io as sio
from .HT import hough_transform
from . import HT
from mmcv.ops import deform_conv2d
from torch.nn.modules.utils import _pair
import math


class convolution(nn.Module):
    def __init__(self, k, inp_dim, out_dim, stride=1, with_bn=True):
        super(convolution, self).__init__()

        pad = (k - 1) // 2
        self.conv = nn.Conv2d(inp_dim, out_dim, (k, k), padding=(pad, pad), stride=(stride, stride), bias=not with_bn)
        self.bn   = nn.BatchNorm2d(out_dim) if with_bn else nn.Sequential()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        conv = self.conv(x)
        bn   = self.bn(conv)
        relu = self.relu(bn)
        return relu

class fully_connected(nn.Module):
    def __init__(self, inp_dim, out_dim, with_bn=True):
        super(fully_connected, self).__init__()
        self.with_bn = with_bn

        self.linear = nn.Linear(inp_dim, out_dim)
        if self.with_bn:
            self.bn = nn.BatchNorm1d(out_dim)
        self.relu   = nn.ReLU(inplace=True)

    def forward(self, x):
        linear = self.linear(x)
        bn     = self.bn(linear) if self.with_bn else linear
        relu   = self.relu(bn)
        return relu

class residual(nn.Module):
    def __init__(self, k, inp_dim, out_dim, stride=1, with_bn=True):
        super(residual, self).__init__()

        self.conv1 = nn.Conv2d(inp_dim, out_dim, (3, 3), padding=(1, 1), stride=(stride, stride), bias=False)
        self.bn1   = nn.BatchNorm2d(out_dim)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_dim, out_dim, (3, 3), padding=(1, 1), bias=False)
        self.bn2   = nn.BatchNorm2d(out_dim)
        
        self.skip  = nn.Sequential(
            nn.Conv2d(inp_dim, out_dim, (1, 1), stride=(stride, stride), bias=False),
            nn.BatchNorm2d(out_dim)
        ) if stride != 1 or inp_dim != out_dim else nn.Sequential()
        self.relu  = nn.ReLU(inplace=True)

    def forward(self, x):
        conv1 = self.conv1(x)
        bn1   = self.bn1(conv1)
        relu1 = self.relu1(bn1)

        conv2 = self.conv2(relu1)
        bn2   = self.bn2(conv2)

        skip  = self.skip(x)
        return self.relu(bn2 + skip)

def make_layer(k, inp_dim, out_dim, modules, layer=convolution, **kwargs):
    layers = [layer(k, inp_dim, out_dim, **kwargs)]
    for _ in range(1, modules):
        layers.append(layer(k, out_dim, out_dim, **kwargs))
    return nn.Sequential(*layers)

def make_layer_revr(k, inp_dim, out_dim, modules, layer=convolution, **kwargs):
    layers = []
    for _ in range(modules - 1):
        layers.append(layer(k, inp_dim, inp_dim, **kwargs))
    layers.append(layer(k, inp_dim, out_dim, **kwargs))
    return nn.Sequential(*layers)

class MergeUp(nn.Module):
    def forward(self, up1, up2):
        return up1 + up2

def make_merge_layer(dim):
    return MergeUp()

# def make_pool_layer(dim):
#     return nn.MaxPool2d(kernel_size=2, stride=2)

def make_pool_layer(dim):
    return nn.Sequential()

def make_unpool_layer(dim):
    return nn.Upsample(scale_factor=2)

def make_kp_layer(cnv_dim, curr_dim, out_dim):
    return nn.Sequential(
        convolution(3, cnv_dim, curr_dim, with_bn=False),
        nn.Conv2d(curr_dim, out_dim, (1, 1))
    )

class DeformConv(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 dilation=1,
                 groups=1,
                 deformable_groups=1,
                 bias=False,
                 batchsize=12):
        assert not bias
        super(DeformConv, self).__init__()

        assert in_channels % groups == 0, \
            'in_channels {} cannot be divisible by groups {}'.format(
                in_channels, groups)
        assert out_channels % groups == 0, \
            'out_channels {} cannot be divisible by groups {}'.format(
                out_channels, groups)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        self.groups = groups
        self.deformable_groups = deformable_groups
        self.bs = batchsize

        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels // self.groups,
                         *self.kernel_size))

        self.reset_parameters()

    def reset_parameters(self):
        n = self.in_channels
        for k in self.kernel_size:
            n *= k
        stdv = 1. / math.sqrt(n)
        self.weight.data.uniform_(-stdv, stdv)

    def forward(self, input, offset, bs):
        return deform_conv2d(input, offset, self.weight, self.stride,
                           self.padding, self.dilation, self.groups,
                           self.deformable_groups, False, bs)

class FADP(nn.Module):
    def __init__(self, cnv_dim, curr_dim, out_dim):
        super(FADP, self).__init__()

        self.conv1 = convolution(3, cnv_dim, cnv_dim // 2, with_bn=False)
        self.conv2 = convolution(3, cnv_dim, cnv_dim // 2, with_bn=False)

        self.fadp1 = DeformConv(cnv_dim // 2, cnv_dim // 2, 3, 1, 1)
        self.fadp2 = DeformConv(cnv_dim // 2, cnv_dim // 2, 3, 1, 1)
        self.off_aux1 = nn.Conv2d(2, 18, 1, bias=False)
        self.off_aux2 = nn.Conv2d(2, 18, 1, bias=False)
        self.off1 = nn.Sequential(
            convolution(3, cnv_dim // 2, curr_dim // 2, with_bn=False),
            nn.Conv2d(curr_dim // 2, out_dim // 2, (1, 1))
        )
        self.off1[-1].bias.data.fill_(-2.19)
        self.off2 = nn.Sequential(
            convolution(3, cnv_dim // 2 , curr_dim // 2, with_bn=False),
            nn.Conv2d(curr_dim // 2, out_dim // 2, (1, 1))
        )
        self.off2[-1].bias.data.fill_(-2.19)
        self.offout1 = nn.Sequential(
            convolution(3, cnv_dim // 2, curr_dim // 2, with_bn=False),
            nn.Conv2d(curr_dim // 2, out_dim // 2, (1, 1))
        )
        self.offout1[-1].bias.data.fill_(-2.19)
        self.offout2 = nn.Sequential(
            convolution(3, cnv_dim // 2, curr_dim // 2, with_bn=False),
            nn.Conv2d(curr_dim // 2, out_dim // 2, (1, 1))
        )
        self.offout2[-1].bias.data.fill_(-2.19)
    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)

        off1 = self.off1(x1)
        off2 = self.off2(x2)
        off = torch.cat((off1, off2), dim = 1)

        
        off_aux1 = self.off_aux1(off1.detach())
        off_aux2 = self.off_aux2(off2.detach())


        out1 = self.fadp1(x1, off_aux1, x1.shape[0])
        out2 = self.fadp2(x2, off_aux2, x2.shape[0])
        out1 = self.offout1(out1)
        out2 = self.offout2(out2)
        out = torch.cat((out1, out2), dim = 1)
        return off, out

# class FADPwh(nn.Module):
#     def __init__(self, cnv_dim, curr_dim, out_dim):
#         super(FADPwh, self).__init__()
#         self.fadp = DeformConv(cnv_dim, cnv_dim, 3, 1, 1)
#         self.off_aux = nn.Conv2d(2, 18, 1, bias=False)
#         self.off = nn.Sequential(
#             convolution(3, cnv_dim, curr_dim, with_bn=False),
#             nn.Conv2d(curr_dim, out_dim, (1, 1))       
#         )
#         self.offout = nn.Sequential(
#             convolution(3, cnv_dim, curr_dim, with_bn=False),
#             nn.Conv2d(curr_dim, out_dim, (1, 1))       
#         )
#     def forward(self, x):
#         off = self.off(x)

#         y = off.detach()
#         off_aux = self.off_aux(y)

#         out = self.fadp(x, off_aux, x.shape[0])
#         out = self.offout(out)
#         return out

def make_kps_layer(cnv_dim, curr_dim, out_dim):
    return nn.Sequential(
        FADP(cnv_dim, curr_dim, out_dim),
    )

# def make_wh_layer(cnv_dim, curr_dim, out_dim):
#     return nn.Sequential(
#         FADPwh(cnv_dim, curr_dim, out_dim)  
#     )

class outDCNconv(nn.Module):
    def __init__(self, cnv_dim, curr_dim, out_dim):
        super(outDCNconv, self).__init__()
        # self.out = nn.Conv2d(curr_dim, out_dim, (1, 1))
        self.conv1 = nn.Conv2d(cnv_dim, cnv_dim, kernel_size=3, dilation=2, stride=1, padding=2)
        self.conv2 = nn.Conv2d(cnv_dim, cnv_dim, kernel_size=3, dilation=2, stride=1, padding=2)
        self.bn1 = nn.BatchNorm2d(cnv_dim)
        self.bn2 = nn.BatchNorm2d(cnv_dim)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        # out = self.out(x)
        return x
        
def make_ct_layer(cnv_dim, curr_dim, out_dim):
    return nn.Sequential(
        outDCNconv(cnv_dim, curr_dim, out_dim),
        convolution(3, cnv_dim, curr_dim, with_bn=False),
        nn.Conv2d(curr_dim, out_dim, (1, 1))
    )

def make_inter_layer(dim):
    return residual(3, dim, dim)

def make_cnv_layer(inp_dim, out_dim):
    return convolution(3, inp_dim, out_dim)

class kp_module(nn.Module):
    def __init__(
        self, n, dims, modules, layer=residual,
        make_up_layer=make_layer, make_low_layer=make_layer,
        make_hg_layer=make_layer, make_hg_layer_revr=make_layer_revr,
        make_pool_layer=make_pool_layer, make_unpool_layer=make_unpool_layer,
        make_merge_layer=make_merge_layer, **kwargs
    ):
        super(kp_module, self).__init__()

        self.n   = n

        curr_mod = modules[0]
        next_mod = modules[1]

        curr_dim = dims[0]
        next_dim = dims[1]

        self.up1  = make_up_layer(
            3, curr_dim, curr_dim, curr_mod, 
            layer=layer, **kwargs
        )  
        self.max1 = make_pool_layer(curr_dim)
        self.low1 = make_hg_layer(
            3, curr_dim, next_dim, curr_mod,
            layer=layer, **kwargs
        )
        self.low2 = kp_module(
            n - 1, dims[1:], modules[1:], layer=layer, 
            make_up_layer=make_up_layer, 
            make_low_layer=make_low_layer,
            make_hg_layer=make_hg_layer,
            make_hg_layer_revr=make_hg_layer_revr,
            make_pool_layer=make_pool_layer,
            make_unpool_layer=make_unpool_layer,
            make_merge_layer=make_merge_layer,
            **kwargs
        ) if self.n > 1 else \
        make_low_layer(
            3, next_dim, next_dim, next_mod,
            layer=layer, **kwargs
        )
        self.low3 = make_hg_layer_revr(
            3, next_dim, curr_dim, curr_mod,
            layer=layer, **kwargs
        )
        self.up2  = make_unpool_layer(curr_dim)

        self.merge = make_merge_layer(curr_dim)

    def forward(self, x):
        up1  = self.up1(x)
        max1 = self.max1(x)
        low1 = self.low1(max1)
        low2 = self.low2(low1)
        low3 = self.low3(low2)
        up2  = self.up2(low3)
        return self.merge(up1, up2)


class SpectralGatingNetwork(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # this weights are valid for h=14 and w=8
        
        self.h = 256 #H
        self.w = 129 #(W/2)+1, this is due to rfft2
        # self.complex_weight = nn.Parameter(torch.randn(10, dim, self.h, self.w, 2, dtype=torch.float32)* 0.02, requires_grad=True)

        self.rconv111 = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, stride=1), nn.BatchNorm2d(dim), nn.ReLU(inplace=True))
        self.iconv111 = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, stride=1), nn.BatchNorm2d(dim), nn.ReLU(inplace=True))
      

        self.rconv33 = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=3, padding=1), nn.BatchNorm2d(dim), nn.ReLU(inplace=True))
        self.iconv33 = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=3, padding=1), nn.BatchNorm2d(dim), nn.ReLU(inplace=True))
        

        self.rconv113 = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, stride=1), nn.BatchNorm2d(dim), nn.ReLU(inplace=True))
        self.iconv113 = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, stride=1), nn.BatchNorm2d(dim), nn.ReLU(inplace=True))
        

    def forward(self, x):

        B, C, H, W = x.shape
        # print("0000000  ", x.shape)
        
        x = x.to(torch.float32)
        x = torch.fft.rfft2(x, dim=(-2, -1), norm='ortho')
        
        real_part = x.real
        imaginary_part = x.imag

        rp = self.rconv111(real_part)
        rp = self.rconv33(rp)
        rp = self.rconv113(rp)

        ip = self.iconv111(imaginary_part)
        ip = self.iconv33(ip)
        ip = self.iconv113(ip)

        rp = rp.to(torch.float32)
        ip = ip.to(torch.float32)

        x = torch.complex(rp, ip)

        # weight = torch.view_as_complex(self.complex_weight)
        # print("1111111  ", weight.shape)
        # x = x * weight
        x = torch.fft.irfft2(x, s=(H, W), dim=(-2, -1), norm='ortho')
        return x
    
class SpectralBlock(nn.Module):
    def __init__(self,
                dim,
                ):
            super().__init__()
            
            self.spn = SpectralGatingNetwork(dim)
            self.conv11 = nn.Conv2d(dim * 2, dim, kernel_size=1)
            self.bn = nn.BatchNorm2d(dim)
            self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        
        x = torch.cat((x, self.spn(x)), dim = 1)  # x = torch.cat((x, self.spn(x)), dim = 1)
        x = self.conv11(x)
        x = self.bn(x)
        x = self.relu(x)
        
        return x



class exkp(nn.Module):
    def __init__(
        self, n, nstack, dims, modules, heads, pre=None, cnv_dim=256, 
        make_tl_layer=None, make_br_layer=None,
        make_cnv_layer=make_cnv_layer, make_heat_layer=make_kp_layer,
        make_tag_layer=make_kp_layer, make_regr_layer=make_kp_layer,
        make_up_layer=make_layer, make_low_layer=make_layer, 
        make_hg_layer=make_layer, make_hg_layer_revr=make_layer_revr,
        make_pool_layer=make_pool_layer, make_unpool_layer=make_unpool_layer,
        make_merge_layer=make_merge_layer, make_inter_layer=make_inter_layer,
        make_ct_layer=make_ct_layer, make_kps_layer=make_kps_layer, 
        kp_layer=residual
    ):
        super(exkp, self).__init__()

        self.nstack    = nstack
        self.heads     = heads

        curr_dim = dims[0]  # 256

        self.pre = nn.Sequential(
            convolution(7, 3, 128, stride=1),
            SpectralBlock(dim = 128),
            residual(3, 128, 256, stride=2)
        ) if pre is None else pre

        self.kps  = nn.ModuleList([
            kp_module(
                n, dims, modules, layer=kp_layer,
                make_up_layer=make_up_layer,
                make_low_layer=make_low_layer,
                make_hg_layer=make_hg_layer,
                make_hg_layer_revr=make_hg_layer_revr,
                make_pool_layer=make_pool_layer,
                make_unpool_layer=make_unpool_layer,
                make_merge_layer=make_merge_layer
            ) for _ in range(nstack)
        ])
        self.cnvs = nn.ModuleList([
            make_cnv_layer(curr_dim, cnv_dim) for _ in range(nstack)
        ])

        self.inters = nn.ModuleList([
            make_inter_layer(curr_dim) for _ in range(nstack - 1)
        ])

        self.inters_ = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(curr_dim, curr_dim, (1, 1), bias=False),
                nn.BatchNorm2d(curr_dim)
            ) for _ in range(nstack - 1)
        ])
        self.cnvs_   = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(cnv_dim, curr_dim, (1, 1), bias=False),
                nn.BatchNorm2d(curr_dim)
            ) for _ in range(nstack - 1)
        ])

        ## keypoint heatmaps
        for head in heads.keys():
            if 'hm' in head:
                module =  nn.ModuleList([
                    make_ct_layer(
                        cnv_dim, curr_dim, heads[head]) for _ in range(nstack)
                ])
                self.__setattr__(head, module)
                for heat in self.__getattr__(head):
                    heat[-1].bias.data.fill_(-2.19)

            elif 'hps' in head:
                module =  nn.ModuleList([
                    make_kps_layer(
                        cnv_dim, curr_dim, heads[head]) for _ in range(nstack)
                ])
                self.__setattr__(head, module)
                # for heat in self.__getattr__(head):
                #     heat[-1].bias.data.fill_(-2.19)
            # elif 'wh' in head:
            #     module =  nn.ModuleList([
            #         make_wh_layer(
            #             cnv_dim, curr_dim, heads[head]) for _ in range(nstack)
            #     ])
            #     self.__setattr__(head, module)

            else:
                module = nn.ModuleList([
                    make_regr_layer(
                        cnv_dim, curr_dim, heads[head]) for _ in range(nstack)
                ])
                self.__setattr__(head, module)


        self.relu = nn.ReLU(inplace=True)
        ############################################################
        matfile = 'vote_index_128_128_3_1.mat'
        if os.path.isfile(matfile):
            print('load vote_index ... ')
            vote_index = sio.loadmat(matfile)['vote_index']
        else:
            print('compute vote_index ... ')
            vote_index = hough_transform(rows=128, cols=128, theta_res=3, rho_res=1)
            sio.savemat(matfile, {'vote_index': vote_index})

        self.vote_index = torch.from_numpy(vote_index).float().contiguous()
        print('vote_index loaded', vote_index.shape)

        self.ht_channels = 32
        self.htiht = nn.ModuleList(
            nn.Sequential(
                HT.CAT_HTIHT(self.vote_index, inplanes = curr_dim, outplanes = self.ht_channels)
            ) for _ in range(nstack)
        )
        ##########################################################

        

    def forward(self, image):
        # print('image shape', image.shape)
        inter = self.pre(image)
        outs  = []

        for ind in range(self.nstack):
            kp_, cnv_  = self.kps[ind], self.cnvs[ind]
            htiht_ = self.htiht[ind]
            kp  = kp_(inter)
            kp  = htiht_(kp)
            cnv = cnv_(kp)

            out = {}
            for head in self.heads:
                if 'hps' in head:
                    layer = self.__getattr__(head)[ind]
                    y1, y2 = layer(cnv)
                    out['hps0'] = y1
                    out[head] = y2
                else:
                    layer = self.__getattr__(head)[ind]
                    y = layer(cnv)
                    out[head] = y
                
            outs.append(out)
            if ind < self.nstack - 1:
                inter = self.inters_[ind](inter) + self.cnvs_[ind](cnv)
                inter = self.relu(inter)
                inter = self.inters[ind](inter)
        return outs


def make_hg_layer(kernel, dim0, dim1, mod, layer=convolution, **kwargs):
    layers  = [layer(kernel, dim0, dim1, stride=2)]
    layers += [layer(kernel, dim1, dim1) for _ in range(mod - 1)]
    return nn.Sequential(*layers)



class HourglassNet(exkp):
    def __init__(self, heads, num_stacks=2):
        n       = 5
        dims    = [256, 256, 384, 384, 384, 512]
        modules = [2, 2, 2, 2, 2, 4]

        super(HourglassNet, self).__init__(
            n, num_stacks, dims, modules, heads,
            make_tl_layer=None,
            make_br_layer=None,
            make_pool_layer=make_pool_layer,
            make_hg_layer=make_hg_layer,
            kp_layer=residual, cnv_dim=256
        )

def get_large_hourglass_net(num_layers, heads, head_conv):
  model = HourglassNet(heads, 2)
  return model
