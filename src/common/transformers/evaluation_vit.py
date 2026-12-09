
import torch
import torch.nn as nn
from timm.models.vision_transformer import Block

from common.transformers.patch_embed_3d import PatchEmbed3d
from common.configs.training_configs import TrainingConfigs

class EvaluationViT(nn.Module): 

    def __init__(self, configs : TrainingConfigs):
        super(EvaluationViT, self ).__init__()
        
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

        # I'm doing this because otherwise output is (B, 512, 2)
        # and the last dimension is not representative of the image
        # resulting in images with patches all the same
        # By flattening, we get (B, 1024) and the linear layers
        # are able to differentiate the pixels in the image

        # Reshapes data to patch-wise
        x = x.reshape(shape=(b, self.img_size**2)) # B, L x w x h
        x = self.secondary_head(x) # B, w x h
        x = x.reshape(shape=(b, self.height, self.img_size, self.img_size)) # B, w, h

        return x

    ##############################
    # FINE-TUNING METHODS
    ##############################

    def prepare_for_finetuning(self, freeze_embeddings=True, freeze_backbone=True):
        # lock model's weights so not to finetune the entire model
        if freeze_backbone:
            for param in self.parameters():
                param.requires_grad = False

        if not freeze_embeddings:
            self.token_embeds = nn.ModuleList(
                [PatchEmbed3d(
                    img_size=self.img_size, 
                    height_size=self.height, 
                    patch_size=self.patch_size, 
                    embed_dim=self.embed_dim) 
                for _ in range(self.var_num)]
            )
            self.token_embeds.requires_grad = True

            self.var_embed = nn.Parameter(torch.zeros(1, self.var_num, self.embed_dim))
            self.var_embed.requires_grad = True

            self.pos_embed = nn.Parameter(torch.zeros(1, self.token_embeds[0].num_patches, self.embed_dim))
            self.pos_embed.requires_grad = True


        # reset the head's weights
        head = nn.ModuleList()
        head.append(nn.Linear(self.embed_dim, 2)) # here we reshape to 2D
        head.append(nn.GELU())
        head = nn.Sequential(*head)
        head.requires_grad = True
        self.head = head 

        secondary_head = nn.ModuleList()
        decoder_depth = 2
        for _ in range(decoder_depth):
            secondary_head.append(nn.Linear(self.embed_dim, self.embed_dim))
            secondary_head.append(nn.GELU())
        secondary_head.append(nn.Linear(self.embed_dim, self.img_size**2 * self.height))
        secondary_head = nn.Sequential(*secondary_head)
        secondary_head.requires_grad = True
        self.secondary_head = secondary_head
