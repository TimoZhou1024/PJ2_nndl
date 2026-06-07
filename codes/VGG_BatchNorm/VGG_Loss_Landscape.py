import argparse
import json
import os
import random
import time
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
from tqdm import tqdm as tqdm

from models.vgg import VGG_A_Light, get_number_of_parameters
from data.loaders import get_cifar_loader

# ## Constants (parameters) initialization
num_workers = 0
batch_size = 128

# add our package dir to path
module_path = os.path.dirname(os.getcwd())
home_path = module_path
figures_path = os.path.join(home_path, 'reports', 'figures')
models_path = os.path.join(home_path, 'reports', 'models')

# Make sure you are using the right device.
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


# Initialize your data loader and
# make sure that dataloader works
# as expected by observing one
# sample from it.
train_loader = get_cifar_loader(train=True, num_workers=num_workers, pin_memory=device.type == 'cuda')
val_loader = get_cifar_loader(train=False, num_workers=num_workers, pin_memory=device.type == 'cuda')
for X,y in train_loader:
    ## --------------------
    # Add code as needed
    print(f'sample_batch={tuple(X.shape)}, sample_labels={tuple(y.shape)}')
    #
    #
    #
    ## --------------------
    break


# This function is used to calculate the accuracy of model classification
def get_accuracy(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            prediction = model(x)
            correct += (prediction.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return correct / total if total else 0.0


# Set a random seed to ensure reproducible results
def set_random_seeds(seed_value=0, device='cpu'):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu':
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_optimizer(name, model, lr, weight_decay):
    if name == 'sgd':
        return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == 'sgd_momentum':
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == 'adam':
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f'Unsupported optimizer: {name}')


def build_criterion(name, label_smoothing):
    if name == 'cross_entropy':
        return nn.CrossEntropyLoss()
    if name == 'label_smoothing':
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if name == 'multi_margin':
        return nn.MultiMarginLoss()
    raise ValueError(f'Unsupported loss function: {name}')


def get_last_linear_weight(model):
    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Linear):
            return module.weight
    raise ValueError('Model does not contain a Linear layer.')


# We use this function to complete the entire
# training process. In order to plot the loss landscape,
# you need to record the loss value of each step.
# Of course, as before, you can test your model
# after drawing a training round and save the curve
# to observe the training
def train(model, optimizer, criterion, train_loader, val_loader, scheduler=None,
          epochs_n=100, best_model_path=None, output_dir=None):
    model.to(device)
    learning_curve = [np.nan] * epochs_n
    train_accuracy_curve = [np.nan] * epochs_n
    val_accuracy_curve = [np.nan] * epochs_n
    max_val_accuracy = 0
    max_val_accuracy_epoch = 0

    batches_n = len(train_loader)
    losses_list = []
    grads = []
    for epoch in tqdm(range(epochs_n), unit='epoch'):
        if scheduler is not None:
            scheduler.step()
        model.train()

        loss_list = []  # use this to record the loss value of each step
        grad = []  # use this to record the loss gradient of each step
        learning_curve[epoch] = 0  # maintain this to plot the training curve

        for data in train_loader:
            x, y = data
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)
            # You may need to record some variable values here
            # if you want to get loss gradient, use
            # grad = model.classifier[4].weight.grad.clone()
            ## --------------------
            # Add your code
            loss_value = loss.item()
            loss_list.append(loss_value)
            learning_curve[epoch] += loss_value
            #
            #
            ## --------------------


            loss.backward()
            grad.append(get_last_linear_weight(model).grad.detach().norm().item())
            optimizer.step()

        losses_list.append(loss_list)
        grads.append(grad)

        learning_curve[epoch] /= batches_n

        # Test your model and save figure here (not required)
        # remember to use model.eval()
        train_accuracy_curve[epoch] = get_accuracy(model, train_loader, device)
        val_accuracy_curve[epoch] = get_accuracy(model, val_loader, device)
        if val_accuracy_curve[epoch] > max_val_accuracy:
            max_val_accuracy = val_accuracy_curve[epoch]
            max_val_accuracy_epoch = epoch + 1
            if best_model_path is not None:
                best_model_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), best_model_path)

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            plt.figure(figsize=(8, 4))
            plt.plot(learning_curve, label='train loss')
            plt.plot(train_accuracy_curve, label='train accuracy')
            plt.plot(val_accuracy_curve, label='test accuracy')
            plt.xlabel('Epoch')
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_dir / 'training_curve.png')
            plt.close()

    return {
        'learning_curve': learning_curve,
        'train_accuracy_curve': train_accuracy_curve,
        'val_accuracy_curve': val_accuracy_curve,
        'losses_list': losses_list,
        'grads': grads,
        'max_val_accuracy': max_val_accuracy,
        'max_val_accuracy_epoch': max_val_accuracy_epoch,
    }


# Maintain two lists: max_curve and min_curve,
# select the maximum value of loss in all models
# on the same step, add it to max_curve, and
# the minimum value to min_curve
def get_loss_envelope(loss_runs):
    flat_runs = [np.asarray(loss_run, dtype=float).reshape(-1) for loss_run in loss_runs]
    min_length = min(len(loss_run) for loss_run in flat_runs)
    aligned = np.vstack([loss_run[:min_length] for loss_run in flat_runs])
    min_curve = aligned.min(axis=0)
    max_curve = aligned.max(axis=0)
    return min_curve, max_curve


# Use this function to plot the final loss landscape,
# fill the area between the two curves can use plt.fill_between()
def plot_loss_landscape(envelopes, output_path):
    plt.figure(figsize=(10, 6))
    for label, (min_curve, max_curve) in envelopes.items():
        steps = np.arange(len(min_curve))
        plt.plot(steps, min_curve, label=f'{label} min loss')
        plt.plot(steps, max_curve, label=f'{label} max loss')
        plt.fill_between(steps, min_curve, max_curve, alpha=0.2)
    plt.xlabel('Training step')
    plt.ylabel('Cross-entropy loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def run(args):
    # Train your model
    # feel free to modify
    output_dir = Path(args.output_dir) / args.run_name
    best_model_path = output_dir / 'weights' / 'best_vgg_a_light.pt'

    set_random_seeds(seed_value=args.seed, device=device)
    model = VGG_A_Light(
        activation=args.activation,
        dropout=args.dropout,
        width_mult=args.width_mult,
    )
    optimizer = build_optimizer(args.optimizer, model, args.lr, args.weight_decay)
    criterion = build_criterion(args.loss, args.label_smoothing)

    print(f'device={device}')
    if device.type == 'cuda':
        print(f'gpu={torch.cuda.get_device_name(0)}')
    print(f'parameters={get_number_of_parameters(model)}')

    start_time = time.time()
    result = train(
        model,
        optimizer,
        criterion,
        train_loader,
        val_loader,
        epochs_n=args.epochs,
        best_model_path=best_model_path,
        output_dir=output_dir,
    )
    elapsed_seconds = time.time() - start_time

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(output_dir / 'loss.txt', np.asarray(result['losses_list'], dtype=object), fmt='%s')
    np.savetxt(output_dir / 'grads.txt', np.asarray(result['grads'], dtype=object), fmt='%s')
    summary = {
        'run_name': args.run_name,
        'model': 'VGG_A_Light',
        'activation': args.activation,
        'dropout': args.dropout,
        'width_mult': args.width_mult,
        'optimizer': args.optimizer,
        'loss': args.loss,
        'label_smoothing': args.label_smoothing,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'n_items': args.n_items,
        'parameters': get_number_of_parameters(model),
        'device': str(device),
        'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
        'best_epoch': result['max_val_accuracy_epoch'],
        'best_val_accuracy': result['max_val_accuracy'],
        'best_test_error': 1.0 - result['max_val_accuracy'],
        'elapsed_seconds': elapsed_seconds,
        'weights_path': str(best_model_path),
    }
    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as file:
        json.dump(summary, file, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description='Train VGG_A_Light baseline on CIFAR-10.')
    parser.add_argument('--run-name', default='vgg_a_light_baseline')
    parser.add_argument('--data-root', default='datasets/cifar10')
    parser.add_argument('--output-dir', default='reports/experiments/task1')
    parser.add_argument('--batch-size', type=int, default=batch_size)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--width-mult', type=float, default=1.0)
    parser.add_argument('--activation', choices=['relu', 'leaky_relu', 'elu'], default='relu')
    parser.add_argument('--loss', choices=['cross_entropy', 'label_smoothing', 'multi_margin'], default='cross_entropy')
    parser.add_argument('--label-smoothing', type=float, default=0.1)
    parser.add_argument('--optimizer', choices=['sgd', 'sgd_momentum', 'adam', 'adamw'], default='adam')
    parser.add_argument('--num-workers', type=int, default=num_workers)
    parser.add_argument('--n-items', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=2020)
    parser.add_argument('--download', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
