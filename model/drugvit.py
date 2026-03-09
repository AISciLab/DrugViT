from einops.layers.torch import Rearrange
import torch
import numpy as np
from torch import nn
import drugvit_cfg as cfg
import math
import warnings
from torch.nn.functional import pad as F_pad
from func import input_padding, out_unpadding
import torch.nn.functional as F

is_local = 1
block_index = 0

def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.ELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class RelativePositionBias(nn.Module):
    def __init__(self, num_buckets, max_distance, num_heads):
        super().__init__()
        self.num_buckets = num_buckets
        self.max_distance = max_distance
        self.relative_attention_bias = nn.Embedding(num_buckets, num_heads)

    def forward(self, relative_position):
        relative_position_bucket = self._relative_position_bucket(
            relative_position,
            num_buckets=self.num_buckets,
            max_distance=self.max_distance,
        )
        values = self.relative_attention_bias(relative_position_bucket)
        return values

    @staticmethod
    def _relative_position_bucket(relative_position, num_buckets=32, max_distance=128):
        ret = 0
        n = -relative_position
        n = torch.max(n, torch.zeros_like(n))
        max_exact = num_buckets // 2
        is_small = n < max_exact
        val_if_large = max_exact + (
            torch.log(n.float() / max_exact) / math.log(max_distance / max_exact) * (num_buckets - max_exact)
        ).long()
        val_if_large = torch.min(val_if_large, torch.full_like(val_if_large, num_buckets - 1))
        ret += torch.where(is_small, n, val_if_large)
        return ret

class Attention_Encoder(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=cfg.num_heads,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        num_local_blocks=4,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.relative_position_bias = RelativePositionBias(
            num_buckets=32,
            max_distance=128,
            num_heads=num_heads,
        )

        self.channel_attention = nn.Sequential(
            nn.Linear(dim, dim // 16),
            nn.ReLU(),
            nn.Linear(dim // 16, dim),
            nn.Sigmoid(),
        )

        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid(),
        )

    def forward(self, x, is_local, block_index=None):
        B, N, C = x.shape

        channel_attn = self.channel_attention(x[:, 1:, :].mean(dim=1, keepdim=True))
        x = x * channel_attn

        if is_local:
            cls_token = x[:, 0:1, :]
            patch_tokens = x[:, 1:, :]

            H = W = int(np.sqrt(N - 1))
            spatial_x = patch_tokens.transpose(1, 2).view(B, C, H, W)
            spatial_attn = torch.cat(
                [
                    torch.mean(spatial_x, dim=1, keepdim=True),
                    torch.max(spatial_x, dim=1, keepdim=True)[0],
                ],
                dim=1,
            )
            spatial_attn = self.spatial_attention(spatial_attn)
            spatial_x = spatial_x * spatial_attn

            patch_tokens = spatial_x.view(B, C, H * W).transpose(1, 2)
            x = torch.cat([cls_token, patch_tokens], dim=1)
        else:
            H = W = int(np.sqrt(N))
            spatial_x = x.transpose(1, 2).view(B, C, H, W)
            spatial_attn = torch.cat(
                [
                    torch.mean(spatial_x, dim=1, keepdim=True),
                    torch.max(spatial_x, dim=1, keepdim=True)[0],
                ],
                dim=1,
            )
            spatial_attn = self.spatial_attention(spatial_attn)
            spatial_x = spatial_x * spatial_attn
            x = spatial_x.view(B, C, N).transpose(1, 2)

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale

        position_ids = torch.arange(N, dtype=torch.long, device=x.device)
        relative_position = position_ids.unsqueeze(1) - position_ids.unsqueeze(0)
        relative_position_bias = self.relative_position_bias(relative_position)
        relative_position_bias = relative_position_bias[:N, :N, :]
        attn = attn + relative_position_bias.permute(2, 0, 1).unsqueeze(0)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Block_Encoder(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.BatchNorm1d,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention_Encoder(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, is_local, block_index=None):
        x = x + self.drop_path(self.attn(self.norm1(x), is_local, block_index))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class VisionTransformer(nn.Module):
    def __init__(
        self,
        embed_dim=cfg.net_dim,
        depth=8,
        num_heads=16,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop_rate=cfg.drop_rate,
        attn_drop_rate=cfg.attn_drop_rate,
        drop_path_rate=cfg.drop_path_rate,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.transformer_encoder = nn.ModuleList(
            [
                Block_Encoder(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )

        self.norm = norm_layer(embed_dim)
        self.multi_scale_outputs = []
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            name = m._get_name()
            if "qkv" in name:
                nn.init.xavier_uniform_(m.weight, gain=1.0 / math.sqrt(2))
            elif "fc2" in name:
                nn.init.xavier_uniform_(m.weight, gain=0.8)
            else:
                nn.init.xavier_uniform_(m.weight, gain=1.0)

            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"cls_embed"}

    def forward(self, x, is_local, block_index=None):
        x = self.pos_drop(x)
        for i, blk in enumerate(self.transformer_encoder):
            x = blk(x, is_local, block_index)
        x = self.norm(x)
        return x

class Vit_local(nn.Module):
    def __init__(self, patch_size=cfg.patch_size, num_patches=cfg.patch_num**2, embed_dim=cfg.embed_dim):
        super().__init__()

        self.register_buffer("pos_embed", self._get_sincos_pos_embed(num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=0.1)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.transformer = VisionTransformer(
            embed_dim=cfg.embed_dim,
            depth=cfg.net_depth,
            num_heads=cfg.num_heads,
            mlp_ratio=4.0,
            qkv_bias=False,
            qk_scale=None,
        )

    def _get_sincos_pos_embed(self, n_position, d_hid):
        def get_position_angle_vec(position):
            return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

        sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
        sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
        sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])

        return torch.FloatTensor(sinusoid_table).unsqueeze(0)

    def forward(self, x):
        local_features = []
        parts = torch.unbind(x, dim=1)
        for i in range(cfg.block_num**2):
            x_part = parts[i]
            cls_tokens = self.cls_token.expand(x_part.shape[0], -1, -1)
            x_part = torch.cat((cls_tokens, x_part), dim=1)
            x_part = x_part + self.pos_embed
            transformer_output = self.transformer(x_part, is_local=True, block_index=i)
            local_features.append(transformer_output[:, 0, :])
        local_features = torch.stack(local_features, dim=1)
        return local_features

class Vit_global(nn.Module):
    @staticmethod
    def _get_sincos_pos_embed(n_position, d_hid):
        def get_position_angle_vec(position):
            return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

        sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
        sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
        sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])

        return torch.FloatTensor(sinusoid_table).unsqueeze(0)

    def __init__(
        self,
        input_dim=cfg.input_dim,
        block_size=cfg.block_size,
        block_num=cfg.block_num,
        embed_dim=cfg.embed_dim,
        net_depth=cfg.net_depth,
        out_dim=cfg.out_dim,
        num_scales=3,
    ):
        super(Vit_global, self).__init__()

        self.patch_embed = nn.Sequential(
            nn.Conv2d(
                cfg.input_dim,
                cfg.embed_dim // 2,
                kernel_size=cfg.patch_size // 4,
                stride=cfg.patch_size // 4,
            ),
            nn.BatchNorm2d(cfg.embed_dim // 2),
            nn.ReLU(),
            nn.Conv2d(cfg.embed_dim // 2, cfg.embed_dim, kernel_size=4, stride=1),
            Rearrange("b em_dim h w -> b (h w) em_dim"),
            nn.LayerNorm([cfg.embed_dim]),
            nn.ReLU(),
        )

        self.local_vit = Vit_local(
            patch_size=cfg.patch_size,
            num_patches=cfg.patch_num**2,
            embed_dim=cfg.net_dim,
        )

        self.register_buffer(
            "global_pos_embed",
            self._get_sincos_pos_embed(block_num**2, cfg.net_dim),
        )

        self.global_vit = VisionTransformer(
            embed_dim=cfg.net_dim,
            depth=net_depth,
            num_heads=cfg.num_heads,
            mlp_ratio=4.0,
            qkv_bias=False,
            qk_scale=None,
        )

        self.final_layer = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, out_dim),
        )
        self.global_weight = nn.Parameter(torch.ones(1) * 0.5)

    def forward(self, x):
        x = Rearrange("b c (h bh) (w bw) -> b c (h w) bh bw", bh=cfg.block_size, bw=cfg.block_size)(x)
        x = Rearrange(
            "b c block_num (bh h)  (bw w) -> b c block_num (h w) bh bw",
            bh=cfg.patch_size,
            bw=cfg.patch_size,
        )(x)
        embedded_patches = []

        for i in range(x.size(2)):
            for j in range(x.size(3)):
                patch = x[:, :, i, j, :]
                embedded_patch = self.patch_embed(patch)
                embedded_patches.append(embedded_patch)

        embedded_patches = torch.stack(embedded_patches, dim=1)

        x = embedded_patches.view(cfg.batch_size, cfg.block_num**2, cfg.patch_num**2, cfg.embed_dim)
        local_features = self.local_vit(x)
        local_features = local_features + self.global_pos_embed
        global_features = self.global_vit(local_features, is_local=False)

        global_feat = global_features.mean(dim=1)
        local_feat = local_features.mean(dim=1)

        global_weight = torch.sigmoid(self.global_weight)
        local_weight = 1 - global_weight

        fused_features = torch.cat(
            [
                global_weight * global_feat,
                local_weight * local_feat,
            ],
            dim=1,
        )

        output = self.final_layer(fused_features)
        return output

