
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

##########################
# For Data Visualization #
##########################  

IMG_PATH = "./imgs/"
def save_image(data, subdir, name):
    data = data.detach().numpy()
    plt.imshow(data, cmap="plasma")#presentation_cmap)
    plt.savefig(f'{IMG_PATH}/{subdir}/{name}.png', transparent=True)
    plt.close()

def save_gif(frame_folder, imgs_name, gif_name, max_frame):
    imgs = [frame_folder + f'{imgs_name}_{i}.png' for i in range(max_frame)]
    frames = [Image.open(image) for image in imgs]
    
    frames[0].save(
        f"{gif_name}.gif", 
        format="GIF", 
        append_images=frames, 
        save_all=True, 
        duration=100, 
        loop=0
    )

    plt.close()

def save_cm(cm, subdir, name):
    cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.imshow(cm, cmap='viridis')
    plt.savefig(f'{IMG_PATH}/{subdir}/{name}.png')
    plt.close()