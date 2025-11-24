import numpy as np
import torch.nn as nn
import torch

from torch.nn.modules import module
import torch.nn.functional as F

class PrototypeGenerator(nn.Module):
    def __init__(self, embed_dim=768, expansion_factor=4, bank_size=32):
        super(PrototypeGenerator, self).__init__()
        self.embed_dim = embed_dim
        self.bank_size = bank_size
        self.conv_feat = nn.Conv2d(embed_dim, embed_dim, stride=(1, 1), kernel_size=(3, 3), padding="same")
        self.prot_mlp = nn.Sequential(
            nn.Linear(embed_dim*2, expansion_factor * embed_dim),
            nn.GELU(),
            nn.Linear(expansion_factor * embed_dim, expansion_factor * embed_dim),
            nn.GELU(),
            nn.Linear(expansion_factor * embed_dim, bank_size + embed_dim)
        )
        self.W_bank = nn.Parameter(torch.randn(bank_size, embed_dim) * .02)

    def forward(self, features, point_features):
        """
        :param features [B, embed_dim, H/4, W/4]
        :param point_features [B, 2, H, W]
        """
        point_pos, point_neg = point_features[:, 0:1], point_features[:, 1:2] # [B, 1, H, W], [B, 1, H, W]

        feat_enc = self.conv_feat(features) # [B, embed_dim, H/4, W/4]
        feat_enc = F.interpolate(feat_enc, point_features.shape[-2:], mode='bilinear') # [B, embed_dim, H, W]
        pos_neg_vector = torch.cat([
            (feat_enc * point_pos).mean(dim=[2, 3]),
            (feat_enc * point_neg).mean(dim=[2, 3])
        ], dim=1) # [B, embed_dim * 2]

        bank_weights_and_prototype = self.prot_mlp(pos_neg_vector) # [B, bank_size + embed_dim]
        prototype = bank_weights_and_prototype[:, self.bank_size:] # [B, embed_dim]

        bank_weights = bank_weights_and_prototype[:, :self.bank_size] # [B, bank_size]
        bank_weights = torch.sigmoid(bank_weights) # [B, bank_size]
        bank_vector = bank_weights @ self.W_bank  # [B, embed_dim]

        return prototype + bank_vector



#################################
#### Taken from the CMX Code ####
#################################

class MLP(nn.Module):
    """
    Linear Embedding:
    """

    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        return x


class ProtGenHead(nn.Module):
    def __init__(self,
                 in_channels=[64, 128, 320, 512],
                 num_classes=40,
                 dropout_ratio=0.1,
                 norm_layer=nn.BatchNorm2d,
                 embed_dim=768,
                 align_corners=False):

        super(ProtGenHead, self).__init__()
        self.num_classes = num_classes
        self.dropout_ratio = dropout_ratio
        self.align_corners = align_corners

        self.in_channels = in_channels

        if dropout_ratio > 0:
            self.dropout = nn.Dropout2d(dropout_ratio)
        else:
            self.dropout = None

        c1_in_channels, c2_in_channels, c3_in_channels, c4_in_channels = self.in_channels

        embedding_dim = embed_dim
        self.linear_c4 = MLP(input_dim=c4_in_channels, embed_dim=embedding_dim)
        self.linear_c3 = MLP(input_dim=c3_in_channels, embed_dim=embedding_dim)
        self.linear_c2 = MLP(input_dim=c2_in_channels, embed_dim=embedding_dim)
        self.linear_c1 = MLP(input_dim=c1_in_channels, embed_dim=embedding_dim)

        self.linear_fuse = nn.Sequential(
            nn.Conv2d(in_channels=embedding_dim * 4, out_channels=embedding_dim, kernel_size=1),
            norm_layer(embedding_dim),
            nn.ReLU(inplace=True)
        )

        self.prot_gen = PrototypeGenerator(embed_dim=embed_dim)
        self.out_bias = nn.Parameter(torch.zeros((1,)))

    def forward(self, inputs, point_features):
        # len=4, 1/4,1/8,1/16,1/32
        c1, c2, c3, c4 = inputs

        ############## MLP decoder on C1-C4 ###########
        n, _, h, w = c4.shape

        _c4 = self.linear_c4(c4).permute(0, 2, 1).reshape(n, -1, c4.shape[2], c4.shape[3])
        _c4 = F.interpolate(_c4, size=c1.size()[2:], mode='bilinear', align_corners=self.align_corners)

        _c3 = self.linear_c3(c3).permute(0, 2, 1).reshape(n, -1, c3.shape[2], c3.shape[3])
        _c3 = F.interpolate(_c3, size=c1.size()[2:], mode='bilinear', align_corners=self.align_corners)

        _c2 = self.linear_c2(c2).permute(0, 2, 1).reshape(n, -1, c2.shape[2], c2.shape[3])
        _c2 = F.interpolate(_c2, size=c1.size()[2:], mode='bilinear', align_corners=self.align_corners)

        _c1 = self.linear_c1(c1).permute(0, 2, 1).reshape(n, -1, c1.shape[2], c1.shape[3])

        _c = self.linear_fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))
        prototype = self.prot_gen(_c, point_features).unsqueeze(2).unsqueeze(3) # [B, embed_dim, 1, 1]
        x = self.dropout(_c)

        x = (prototype * x).sum(dim=1, keepdim=True) + self.out_bias

        return x


if __name__ == '__main__':
    test_head = ProtGenHead()
    test_inputs = [
        torch.randn((4, 64, 128, 128)),
        torch.randn((4, 128, 64, 64)),
        torch.randn((4, 320, 32, 32)),
        torch.randn((4, 512, 16, 16))
    ]
    test_point_features = torch.rand((4, 2, 512, 512))

    output = test_head(test_inputs, test_point_features)
    print(output.shape)