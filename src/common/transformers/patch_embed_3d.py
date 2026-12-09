
import torch.nn as nn

class PatchEmbed3d(nn.Module):
    """ 
    ### 3D Tensor to Patch Embedding

    It seems I can't use 2d patch embedding and the channels for the height, 
    as it reduces too much the latent space. 
    Using conv3d on the other hand works fine.
    """
    def __init__(
            self,
            img_size=224,
            height_size=4,
            patch_size=16,
            in_chans=1,
            embed_dim=768,
            norm_layer=None,
            flatten=True,
            bias=True,
            stride=None,
    ):
        super().__init__()
        self.height_size = height_size
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.grid_height = height_size // patch_size
        self.num_patches = self.grid_size[0] * self.grid_size[1] * self.grid_height
        self.flatten = flatten

        if stride is None: stride = patch_size

        self.latent_out_dim = int(((img_size - (patch_size-1) -1) / stride + 1)**2 * ((height_size - (patch_size-1) -1) / stride + 1))

        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=stride, bias=bias)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        _, _, H, Lat, Lon = x.shape
        assert H == self.height_size, f"Input image height ({H}) doesn't match model ({self.height_size})."
        assert Lat == self.img_size, f"Input image lat ({Lat}) doesn't match model ({self.img_size})."
        assert Lon == self.img_size, f"Input image lon ({Lon}) doesn't match model ({self.img_size})."
        x = self.proj(x)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # BCHW -> BNC
        x = self.norm(x)
        return x

