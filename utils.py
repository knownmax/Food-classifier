import torch, os, random, pandas as pd, numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms as T



def tr_2_im(t, t_type='rgb'):
    gray_tfs = T.Compose([
        T.Normalize(mean=[-0.5], std=[2.0])  # Inverse of (x - 0.5) * 2
    ])
    
    rgb_tfs = T.Compose([
        T.Normalize(mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225], std=[1/0.229, 1/0.224, 1/0.225])  # Inverse normalization
    ])

    # Choose the correct inverse transformation
    invTrans = gray_tfs if t_type == 'gray' else rgb_tfs

    # Convert tensor to numpy image
    img = (invTrans(t) * 255).detach().cpu().permute(1, 2, 0).numpy().astype(np.uint8)
    
    return img


def visualize(data, num_im, rows, cmap='gray', class_name=None, data_name=None, save_file=None):
    if save_file:
        os.makedirs(save_file, exist_ok=True)

    # Validate colormap
    cmap_dict = {'rgb': None, 'gray': 'gray'}
    assert cmap in cmap_dict, "cmap must be 'rgb' or 'gray'."
    cmap = cmap_dict[cmap]

    plt.figure(figsize=(18, 10))
    
    index = [random.randint(0, len(data) - 1) for _ in range(num_im)]
    cols = num_im // rows

    for i, idx in enumerate(index):
        im, gt = data[idx]
        plt.subplot(rows, cols, i + 1)
        plt.imshow(tr_2_im(im, cmap), cmap=cmap)  # Pass the colormap correctly
        plt.axis('off')
        if class_name:
            plt.title(f'Label => {class_name[gt]}')

    if save_file and data_name:
        plt.savefig(f'{save_file}/{data_name}.png', bbox_inches='tight')
    plt.show()

def visualization(metrics, save_file=None, data_name=None):
    if save_file:
        os.makedirs(save_file, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(metrics['tr_acc_sc'], label='Train Accuracy Score')
    plt.plot(metrics['val_acc_sc'], label='Validation Accuracy Score')
    plt.title('Train and Validation Accuracy Score')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy Score')
    plt.xticks(np.arange(len(metrics['val_acc_sc'])), [i + 1 for i in range(len(metrics['val_acc_sc']))])
    plt.legend()

    if save_file and data_name:
        plt.savefig(f'{save_file}/{data_name}_accuracy.png', bbox_inches='tight')
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(metrics['tr_loss_sc'], label='Train Loss')
    plt.plot(metrics['val_loss_sc'], label='Validation Loss')
    plt.title('Train and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss Score')
    plt.xticks(np.arange(len(metrics['val_loss_sc'])), [i + 1 for i in range(len(metrics['val_loss_sc']))])
    plt.legend()

    if save_file and data_name:
        plt.savefig(f'{save_file}/{data_name}_loss.png', bbox_inches='tight')
    plt.show()


    
