import torch
import torch.nn as nn


class Attention(nn.Module):
    def __init__(self, in_channels):
        super(Attention, self).__init__()
        model = []
        out_channels = int(in_channels / 2)
        model += [ConvLeakyRelu2d(in_channels, out_channels)]
        model += [ConvLeakyRelu2d(out_channels, out_channels)]
        model += [ConvLeakyRelu2d(out_channels, 4, activation='Sigmod', kernel_size=3, padding=1, stride=1)]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        out = self.model(x)
        return out


class ConvLeakyRelu2d(nn.Module):

    def __init__(self, in_channels, out_channels,
                 norm='Group', activation='ReLU',
                 kernel_size=3, padding=1, stride=1,
                 dilation=1, num_groups=32):
        super(ConvLeakyRelu2d, self).__init__()

        model = []
        model += [nn.Conv2d(in_channels, out_channels,
                            kernel_size=kernel_size,
                            padding=padding,
                            stride=stride,
                            dilation=dilation,
                            groups=out_channels,
                            bias=(norm is None))]

        if norm == 'Batch':
            model += [nn.BatchNorm2d(out_channels)]
        elif norm == 'Group':
            g = min(num_groups, out_channels)
            model += [nn.GroupNorm(g, out_channels)]

        if activation == 'LReLU':
            model += [nn.LeakyReLU(inplace=True)]
        elif activation == 'ReLU':
            model += [nn.ReLU(inplace=True)]
        elif activation == 'Sigmoid':
            model += [nn.Sigmoid()]
        elif activation == 'Tanh':
            model += [nn.Tanh()]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)



class SplitModule(nn.Module):
    def __init__(self, in_channels, mid_channels=None, activation='relu', norm='Group', num_groups=32):
        super(SplitModule, self).__init__()
        assert in_channels % 4 == 0, "in_channels must be divisible by 4"
        c = in_channels // 4
        mid_channels = mid_channels or c

        act_layer = {
            'relu': nn.ReLU(inplace=True),
            'leakyrelu': nn.LeakyReLU(0.1, inplace=True),
            'gelu': nn.GELU(),
            'silu': nn.SiLU(inplace=True)
        }.get(activation.lower(), nn.ReLU(inplace=True))

        def make_norm_layer(channels):
            if norm == 'Batch':
                return nn.BatchNorm2d(channels)
            elif norm == 'Group':
                g = min(num_groups, channels)
                return nn.GroupNorm(g, channels)
            elif norm == 'Instance':
                return nn.InstanceNorm2d(channels, affine=True)
            elif norm == 'Layer':
                return nn.LayerNorm([channels, 1, 1])
            else:
                return nn.Identity()

        def make_branch():
            layers = [
                nn.Conv2d(c, mid_channels, kernel_size=3, stride=1, padding=1, groups=c, bias=(norm is None)),
                make_norm_layer(mid_channels),
                act_layer,
                nn.Conv2d(mid_channels, c, kernel_size=3, stride=1, padding=1, groups=c, bias=(norm is None)),
                make_norm_layer(c),
                act_layer
            ]
            return nn.Sequential(*layers)

        self.branch_left = make_branch()
        self.branch_right = make_branch()
        self.branch_up = make_branch()
        self.branch_down = make_branch()

    def forward(self, x):
        x_left, x_right, x_up, x_down = torch.chunk(x, 4, dim=1)

        out_left = self.branch_left(x_left)
        out_right = self.branch_right(x_right)
        out_up = self.branch_up(x_up)
        out_down = self.branch_down(x_down)

        return out_left, out_right, out_up, out_down


class DSCM(nn.Module):
    def __init__(self, in_channels, out_channels, attention=1):
        super(DSCM, self).__init__()
        self.out_channels = out_channels
        self.irnn1 = SplitModule(self.out_channels)
        self.irnn2 = SplitModule(self.out_channels)
        self.conv_in = ConvLeakyRelu2d(in_channels, in_channels, activation='ReLU')
        self.conv2 = ConvLeakyRelu2d(in_channels, in_channels,  kernel_size=3, padding=1, stride=1)
        self.conv3 = ConvLeakyRelu2d(in_channels, in_channels, kernel_size=3, padding=1, stride=1)
        self.attention = attention
        self.attention_layer = Attention(in_channels)
        self.conv_out = ConvLeakyRelu2d(in_channels, in_channels, activation='ReLU', kernel_size=3, padding=1,
                                        stride=1)

    def forward(self, x):
        weight = self.attention_layer(x)
        out = self.conv_in(x)
        top_up, top_right, top_down, top_left = self.irnn1(out)

        if self.attention:
            top_up.mul(weight[:, 0:1, :, :])
            top_right.mul(weight[:, 1:2, :, :])
            top_down.mul(weight[:, 2:3, :, :])
            top_left.mul(weight[:, 3:4, :, :])
        out = torch.cat([top_up, top_right, top_down, top_left], dim=1)
        out = self.conv2(out)
        top_up, top_right, top_down, top_left = self.irnn2(out)

        if self.attention:
            top_up.mul(weight[:, 0:1, :, :])
            top_right.mul(weight[:, 1:2, :, :])
            top_down.mul(weight[:, 2:3, :, :])
            top_left.mul(weight[:, 3:4, :, :])

        out = torch.cat([top_up, top_right, top_down, top_left], dim=1)
        out = self.conv3(out)
        mask = self.conv_out(out)
        return mask
