import argparse, timm, torch, random, pandas as pd, numpy as np
import torchvision.transforms as T
from dataset import get_dls
from utils import visualize, visualization
from train import train, set_up
from tqdm import tqdm


def run(args):
    mean, std, im_size= [0.495, 0.456, 0.406], [0.229, 0.224, 0.225], 224
    tfs=T.Compose([T.Resize((im_size, im_size)),
      T.ToTensor(),
      T.Normalize(mean=mean, std=std)])
    tr_dl, val_dl, ts_dl, classes=get_dls(root=args.data_path, transformations=tfs, bs=args.batch_size)
    data_name  = {tr_dl:'train', val_dl:'valid', ts_dl: 'test'}
    for data, name in data_name.items():
        visualize(data=data.dataset, num_im=args.namber_im, rows=args.rows, cmap=args.rgb, class_name=list(classes.keys()), save_file=args.save_file, data_name=name)
    print(f'\n  Sample images are being save in a file named{args.save_file}!\n')

    model = timm.create_model(model_name=args.model_nomi, pretrained=True, num_classes =len(classes))
    device, model, optimizer, loss_fn, epochs = set_up(model, args.number_epochs)
    print(epochs)


    results = train(model, tr_dl, val_dl, loss_fn, optimizer, device, epochs=epochs, save_prefix=args.save_file, save_dir=args.save_dir, threshold = 0.001)


    print('\nTrain finished')
    visualization(results,  save_file = args.learn_rate, data_name = args.save_file)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dogs Types classification")
    parser.add_argument("-dp", "--data_path", type=str, default="dog_dataset", help="path of dataset")
    parser.add_argument("-nm", "--namber_im", type=str, default= 20 , help=" number of images")
    parser.add_argument("-rw", "--rows", type=int, default= 4, help="Classes names")
    parser.add_argument("-rb", "--rgb", type=str, default= 'rgb', help=" red green blue ")
    parser.add_argument("-sd", "--save_dir", type=str, default= "saved_models", help="Save the model")
    parser.add_argument("-sp", "--save_dirs", type=str, default= "save_inference_images", help="Save the model")
    parser.add_argument("-lr", "--learn_rate", type=str, default= "save_learning_rate", help="Save the model")
    parser.add_argument("-sv", "--save_file", type=str, default="Dogs", help="File for saving visualization sample images") 
    parser.add_argument("-bs", "--batch_size", type=int, default= 32, help="Batch_size")         
    parser.add_argument("-mn", "--model_nomi", type=str, default="rexnet_150", help="AI Model Nomi")
    parser.add_argument("-my", "--model_yulagi", type=str, default="saved_models/dogs_best_model.pth", help="Trained model")
    parser.add_argument('-ep',  "--number_epochs", type=int, default=15,  help='Number of training epochs')

    args = parser.parse_args()
    run(args)