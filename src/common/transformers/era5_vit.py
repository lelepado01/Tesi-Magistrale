
import numpy as np
import torch
import torch.nn as nn
from timm.models.vision_transformer import Block, trunc_normal_

from common.transformers.patch_embed_3d import PatchEmbed3d
from common.utils.init_helpers import get_2d_sincos_embed, get_1d_sincos_embed_from_grid, _init_weights
from common.configs.training_configs import TrainingConfigs

class Era5ViT(nn.Module): 

    def __init__(self, configs : TrainingConfigs):
        super(Era5ViT, self ).__init__()
        
        drop_rate = 0.1
        depth = configs.vit_depth
        num_heads = 16
        mlp_ratio = 4
        self.embed_dim = configs.vit_embedding_dim
        drop_path = 0.1
        decoder_depth = 1

        self.patch_size = 2

        self.var_num = configs.var_num

        self.img_size = configs.image_size
        self.height = configs.height


        # --------------------------------------------------------------------------
        # Embedding
        self.token_embeds = nn.ModuleList(
            [PatchEmbed3d(
                img_size=self.img_size, 
                height_size=self.height, 
                patch_size=self.patch_size, 
                embed_dim=self.embed_dim) 
            for _ in range(self.var_num)]
        )

        self.var_embed = nn.Parameter(torch.zeros(1, self.var_num, self.embed_dim), requires_grad=True)

        self.var_query = nn.Parameter(torch.zeros(1, 1, self.embed_dim), requires_grad=True)
        self.var_agg = nn.MultiheadAttention(self.embed_dim, num_heads, batch_first=True)

        self.pos_embed = nn.Parameter(torch.zeros(1, self.token_embeds[0].num_patches, self.embed_dim), requires_grad=True)

        # --------------------------------------------------------------------------
        # ViT backbone
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList(
            [
                Block(
                    self.embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias=True,
                    drop_path=dpr[i],
                    norm_layer=nn.LayerNorm,
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(self.embed_dim)

        # --------------------------------------------------------------------------
        # Prediction Head
        self.head = nn.ModuleList()
        for _ in range(decoder_depth):
            self.head.append(nn.Linear(self.embed_dim, self.embed_dim))
            self.head.append(nn.GELU())
             
        self.head.append(nn.Linear(self.embed_dim, self.embed_dim//2))
        self.head.append(nn.Linear(self.embed_dim//2, self.var_num * self.patch_size**3))
        self.head = nn.Sequential(*self.head)

        # --------------------------------------------------------------------------

        self.init_weights()

    def init_weights(self):
        for i in range(len(self.token_embeds)):
            w = self.token_embeds[i].proj.weight.data
            trunc_normal_(w.view([w.shape[0], -1]), std=0.02)

        pos_embed = get_2d_sincos_embed(
            self.embed_dim,
            self.img_size // self.patch_size,
            self.img_size // self.patch_size,
            self.height // self.patch_size,
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        var_embed = get_1d_sincos_embed_from_grid(self.embed_dim, np.arange(self.var_num))
        self.var_embed.data.copy_(torch.from_numpy(var_embed).float().unsqueeze(0))

        self.apply(_init_weights)

    def forward(self, x):
        # x = B, V, Height, Lat, Lon
        embeds = []
        for i in range(self.var_num):
            current_var = x[:, i : i + 1] # B, 1, Height, Lat, Lon
            embeds.append(self.token_embeds[i](current_var))
        x = torch.stack(embeds, dim=1)  # B, V, P, E

        # Add variable embedding
        x = x + self.var_embed.unsqueeze(2) # B, V, P, E

        b, _, p, _ = x.shape
        x = x.permute(0, 2, 1, 3)  # B, P, V, E
        x = x.flatten(0, 1)  # BxP, V, E

        var_query = self.var_query.repeat_interleave(x.shape[0], dim=0) # BxP, 1, E
        x, _ = self.var_agg(var_query, x, x) # BxP, 1, E
        x = x.squeeze() # BxP, E
        x = x.unflatten(dim=0, sizes=(b, p)) # B, L, E
    
        x = x + self.pos_embed # B, L, E

        x = self.pos_drop(x) # B, L, E

        # ViT backbone
        for blk in self.blocks:
            x = blk(x) # B, L, E
        x = self.norm(x) # B, L, E

        # Prediction head
        x = self.head(x) # B, L, V x Height x P x P

        v = self.var_num
        p = self.patch_size
        h = self.height // p
        Lat = self.img_size // p
        Lon = self.img_size // p
        assert h * Lat * Lon == x.shape[1]

        # Re-orders data patch-wise, 
        # then joins patches in three dimensions
        x = x.reshape(shape=(b, h, Lat, Lon, p, p, p, v))
        x = torch.einsum("bhxypqmv->bvhpxqym", x)
        x = x.reshape(shape=(b, v, h * p, Lat * p, Lon * p))

        return x