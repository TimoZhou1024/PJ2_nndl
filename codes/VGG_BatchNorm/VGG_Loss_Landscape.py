import argparse
import json
import math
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

from models.vgg import VGG_A, VGG_A_Light, VGG_BatchNorm, get_number_of_parameters
from data.loaders import get_cifar_loader

CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck',
]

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


def build_model(args):
    if args.model == 'vgg_a_light':
        return VGG_A_Light(
            activation=args.activation,
            dropout=args.dropout,
            width_mult=args.width_mult,
        )
    if args.model == 'vgg_a':
        return VGG_A()
    if args.model == 'vgg_batchnorm':
        return VGG_BatchNorm()
    raise ValueError(f'Unsupported model: {args.model}')


def get_last_linear_weight(model):
    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Linear):
            return module.weight
    raise ValueError('Model does not contain a Linear layer.')


def get_classifier_gradient_weight(model):
    if hasattr(model, 'classifier') and len(model.classifier) > 4 and isinstance(model.classifier[4], nn.Linear):
        return model.classifier[4].weight
    return get_last_linear_weight(model)


def get_full_gradient_norm(model):
    squared_norm = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            squared_norm += parameter.grad.detach().pow(2).sum().item()
    return float(np.sqrt(squared_norm))


def get_full_gradient_vector(model):
    gradients = []
    for parameter in model.parameters():
        if parameter.grad is not None:
            gradients.append(parameter.grad.detach().flatten().cpu())
    if not gradients:
        return torch.empty(0)
    return torch.cat(gradients)


def get_parameter_vector(model):
    return torch.cat([parameter.detach().flatten().cpu() for parameter in model.parameters()])


def get_first_conv_weight(model):
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            return module.weight
    raise ValueError('Model does not contain a Conv2d layer.')


def denormalize_cifar(images):
    return (images * 0.5 + 0.5).clamp(0, 1)


def plot_first_layer_filters(model, output_path, max_filters=32):
    weights = get_first_conv_weight(model).detach().cpu()
    filters = weights[:max_filters]
    filters = filters - filters.amin(dim=(1, 2, 3), keepdim=True)
    filters = filters / (filters.amax(dim=(1, 2, 3), keepdim=True) + 1e-8)
    cols = int(math.ceil(math.sqrt(len(filters))))
    rows = int(math.ceil(len(filters) / cols))

    plt.figure(figsize=(cols * 1.5, rows * 1.5))
    for index, conv_filter in enumerate(filters):
        plt.subplot(rows, cols, index + 1)
        plt.imshow(conv_filter.permute(1, 2, 0).numpy())
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def compute_confusion_matrix(model, data_loader, device, num_classes=10):
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device, non_blocking=True)
            prediction = model(x).argmax(dim=1).cpu().numpy()
            target = y.numpy()
            for true_label, pred_label in zip(target, prediction):
                confusion[true_label, pred_label] += 1
    return confusion


def plot_confusion_matrix(confusion, output_path):
    plt.figure(figsize=(8, 7))
    plt.imshow(confusion, interpolation='nearest', cmap='Blues')
    plt.colorbar()
    ticks = np.arange(len(CIFAR10_CLASSES))
    plt.xticks(ticks, CIFAR10_CLASSES, rotation=45, ha='right')
    plt.yticks(ticks, CIFAR10_CLASSES)
    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_prediction_examples(model, data_loader, device, output_path, max_samples=16):
    model.eval()
    images, labels = next(iter(data_loader))
    images = images[:max_samples]
    labels = labels[:max_samples]
    with torch.no_grad():
        predictions = model(images.to(device)).argmax(dim=1).cpu()

    display_images = denormalize_cifar(images).permute(0, 2, 3, 1).numpy()
    cols = int(math.ceil(math.sqrt(len(display_images))))
    rows = int(math.ceil(len(display_images) / cols))

    plt.figure(figsize=(cols * 2.0, rows * 2.2))
    for index, image in enumerate(display_images):
        plt.subplot(rows, cols, index + 1)
        plt.imshow(image)
        true_name = CIFAR10_CLASSES[int(labels[index])]
        pred_name = CIFAR10_CLASSES[int(predictions[index])]
        color = 'green' if labels[index] == predictions[index] else 'red'
        plt.title(f'T:{true_name}\nP:{pred_name}', color=color, fontsize=8)
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def summarize_confusions(confusion, top_k=5):
    off_diagonal = confusion.copy()
    np.fill_diagonal(off_diagonal, 0)
    pairs = []
    for _ in range(top_k):
        true_label, pred_label = np.unravel_index(off_diagonal.argmax(), off_diagonal.shape)
        count = int(off_diagonal[true_label, pred_label])
        if count == 0:
            break
        pairs.append({
            'true': CIFAR10_CLASSES[true_label],
            'predicted': CIFAR10_CLASSES[pred_label],
            'count': count,
        })
        off_diagonal[true_label, pred_label] = 0
    return pairs


def create_network_insights(model, data_loader, device, output_dir, max_samples=16):
    output_dir.mkdir(parents=True, exist_ok=True)
    filter_path = output_dir / 'first_layer_filters.png'
    confusion_path = output_dir / 'confusion_matrix.png'
    examples_path = output_dir / 'prediction_examples.png'

    plot_first_layer_filters(model, filter_path)
    confusion = compute_confusion_matrix(model, data_loader, device, num_classes=len(CIFAR10_CLASSES))
    plot_confusion_matrix(confusion, confusion_path)
    plot_prediction_examples(model, data_loader, device, examples_path, max_samples=max_samples)

    insight_summary = {
        'filter_visualization': str(filter_path),
        'confusion_matrix': str(confusion_path),
        'prediction_examples': str(examples_path),
        'accuracy_from_confusion': float(np.trace(confusion) / confusion.sum()),
        'top_confusions': summarize_confusions(confusion),
    }
    with open(output_dir / 'insights_summary.json', 'w', encoding='utf-8') as file:
        json.dump(insight_summary, file, indent=2)
    return insight_summary


# We use this function to complete the entire
# training process. In order to plot the loss landscape,
# you need to record the loss value of each step.
# Of course, as before, you can test your model
# after drawing a training round and save the curve
# to observe the training
def train(model, optimizer, criterion, train_loader, val_loader, scheduler=None,
          epochs_n=100, best_model_path=None, output_dir=None,
          record_full_gradient_metrics=False):
    model.to(device)
    learning_curve = [np.nan] * epochs_n
    train_accuracy_curve = [np.nan] * epochs_n
    val_accuracy_curve = [np.nan] * epochs_n
    max_val_accuracy = 0
    max_val_accuracy_epoch = 0

    batches_n = len(train_loader)
    losses_list = []
    grads = []
    gradient_vector_differences = []
    gradient_cosine_similarities = []
    gradient_difference_over_distances = []
    previous_gradient_vector = None
    previous_parameter_vector = None
    for epoch in tqdm(range(epochs_n), unit='epoch'):
        if scheduler is not None:
            scheduler.step()
        model.train()

        loss_list = []  # use this to record the loss value of each step
        grad = []  # use this to record the loss gradient of each step
        grad_vector_diff = []
        grad_cosine_similarity = []
        grad_diff_over_distance = []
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
            grad.append(get_classifier_gradient_weight(model).grad.detach().norm().item())
            if record_full_gradient_metrics:
                current_gradient_vector = get_full_gradient_vector(model)
                current_parameter_vector = get_parameter_vector(model)
                if previous_gradient_vector is not None:
                    gradient_difference = (current_gradient_vector - previous_gradient_vector).norm().item()
                    cosine_similarity = torch.nn.functional.cosine_similarity(
                        current_gradient_vector.unsqueeze(0),
                        previous_gradient_vector.unsqueeze(0),
                    ).item()
                    parameter_distance = (current_parameter_vector - previous_parameter_vector).norm().item()
                    grad_vector_diff.append(gradient_difference)
                    grad_cosine_similarity.append(cosine_similarity)
                    grad_diff_over_distance.append(gradient_difference / (parameter_distance + 1e-12))
                else:
                    grad_vector_diff.append(0.0)
                    grad_cosine_similarity.append(1.0)
                    grad_diff_over_distance.append(0.0)
                previous_gradient_vector = current_gradient_vector
                previous_parameter_vector = current_parameter_vector
            optimizer.step()

        losses_list.append(loss_list)
        grads.append(grad)
        if record_full_gradient_metrics:
            gradient_vector_differences.append(grad_vector_diff)
            gradient_cosine_similarities.append(grad_cosine_similarity)
            gradient_difference_over_distances.append(grad_diff_over_distance)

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
        'gradient_vector_differences': gradient_vector_differences,
        'gradient_cosine_similarities': gradient_cosine_similarities,
        'gradient_difference_over_distances': gradient_difference_over_distances,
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
def plot_loss_landscape(envelopes, output_path, ylabel='Cross-entropy loss'):
    plt.figure(figsize=(10, 6))
    for label, (min_curve, max_curve) in envelopes.items():
        steps = np.arange(len(min_curve))
        plt.plot(steps, min_curve, label=f'{label} min loss')
        plt.plot(steps, max_curve, label=f'{label} max loss')
        plt.fill_between(steps, min_curve, max_curve, alpha=0.2)
    plt.xlabel('Training step')
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def load_loss_runs(loss_files):
    if not loss_files:
        raise ValueError('No loss files were provided.')
    return [np.loadtxt(loss_file) for loss_file in loss_files]


def plot_loss_landscape_from_files(standard_loss_files, bn_loss_files, output_path):
    standard_runs = load_loss_runs(standard_loss_files)
    bn_runs = load_loss_runs(bn_loss_files)
    envelopes = {
        'VGG-A': get_loss_envelope(standard_runs),
        'VGG-A + BN': get_loss_envelope(bn_runs),
    }
    plot_loss_landscape(envelopes, output_path)
    summary = {
        'output_path': str(output_path),
        'standard_loss_files': [str(loss_file) for loss_file in standard_loss_files],
        'bn_loss_files': [str(loss_file) for loss_file in bn_loss_files],
        'standard_mean_envelope_width': float(np.mean(envelopes['VGG-A'][1] - envelopes['VGG-A'][0])),
        'bn_mean_envelope_width': float(np.mean(envelopes['VGG-A + BN'][1] - envelopes['VGG-A + BN'][0])),
    }
    with open(output_path.with_suffix('.json'), 'w', encoding='utf-8') as file:
        json.dump(summary, file, indent=2)
    return summary


def load_grad_runs(grad_files):
    if not grad_files:
        raise ValueError('No gradient files were provided.')
    return [np.loadtxt(grad_file) for grad_file in grad_files]


def get_gradient_change_runs(grad_runs):
    change_runs = []
    for grad_run in grad_runs:
        flat_grad = np.asarray(grad_run, dtype=float).reshape(-1)
        change_runs.append(np.abs(np.diff(flat_grad)))
    return change_runs


def plot_gradient_envelope(standard_grad_files, bn_grad_files, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    standard_grad_runs = load_grad_runs(standard_grad_files)
    bn_grad_runs = load_grad_runs(bn_grad_files)

    standard_grad_envelope = get_loss_envelope(standard_grad_runs)
    bn_grad_envelope = get_loss_envelope(bn_grad_runs)
    plot_loss_landscape(
        {
            'VGG-A gradient': standard_grad_envelope,
            'VGG-A + BN gradient': bn_grad_envelope,
        },
        output_dir / 'gradient_envelope.png',
        ylabel='Full-network gradient L2 norm',
    )

    standard_change_runs = get_gradient_change_runs(standard_grad_runs)
    bn_change_runs = get_gradient_change_runs(bn_grad_runs)
    standard_change_envelope = get_loss_envelope(standard_change_runs)
    bn_change_envelope = get_loss_envelope(bn_change_runs)
    plot_loss_landscape(
        {
            'VGG-A gradient change': standard_change_envelope,
            'VGG-A + BN gradient change': bn_change_envelope,
        },
        output_dir / 'gradient_change_envelope.png',
        ylabel='Adjacent gradient-norm change',
    )

    standard_grad_width = standard_grad_envelope[1] - standard_grad_envelope[0]
    bn_grad_width = bn_grad_envelope[1] - bn_grad_envelope[0]
    standard_change_width = standard_change_envelope[1] - standard_change_envelope[0]
    bn_change_width = bn_change_envelope[1] - bn_change_envelope[0]
    summary = {
        'gradient_envelope': str(output_dir / 'gradient_envelope.png'),
        'gradient_change_envelope': str(output_dir / 'gradient_change_envelope.png'),
        'standard_gradient_mean_envelope_width': float(np.mean(standard_grad_width)),
        'bn_gradient_mean_envelope_width': float(np.mean(bn_grad_width)),
        'standard_gradient_max_envelope_width': float(np.max(standard_grad_width)),
        'bn_gradient_max_envelope_width': float(np.max(bn_grad_width)),
        'standard_gradient_change_mean_envelope_width': float(np.mean(standard_change_width)),
        'bn_gradient_change_mean_envelope_width': float(np.mean(bn_change_width)),
        'standard_gradient_change_max_envelope_width': float(np.max(standard_change_width)),
        'bn_gradient_change_max_envelope_width': float(np.max(bn_change_width)),
        'standard_grad_files': [str(grad_file) for grad_file in standard_grad_files],
        'bn_grad_files': [str(grad_file) for grad_file in bn_grad_files],
    }
    with open(output_dir / 'gradient_analysis.json', 'w', encoding='utf-8') as file:
        json.dump(summary, file, indent=2)
    return summary


def plot_gradient_vector_metric(metric_name, standard_metric_files, bn_metric_files, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    standard_runs = load_grad_runs(standard_metric_files)
    bn_runs = load_grad_runs(bn_metric_files)
    standard_envelope = get_loss_envelope(standard_runs)
    bn_envelope = get_loss_envelope(bn_runs)
    output_path = output_dir / f'{metric_name}_envelope.png'
    plot_loss_landscape(
        {
            f'VGG-A {metric_name}': standard_envelope,
            f'VGG-A + BN {metric_name}': bn_envelope,
        },
        output_path,
        ylabel=metric_name.replace('_', ' '),
    )
    standard_width = standard_envelope[1] - standard_envelope[0]
    bn_width = bn_envelope[1] - bn_envelope[0]
    return {
        f'{metric_name}_envelope': str(output_path),
        f'standard_{metric_name}_mean_envelope_width': float(np.mean(standard_width)),
        f'bn_{metric_name}_mean_envelope_width': float(np.mean(bn_width)),
        f'standard_{metric_name}_max_envelope_width': float(np.max(standard_width)),
        f'bn_{metric_name}_max_envelope_width': float(np.max(bn_width)),
        f'standard_{metric_name}_files': [str(metric_file) for metric_file in standard_metric_files],
        f'bn_{metric_name}_files': [str(metric_file) for metric_file in bn_metric_files],
    }


def plot_full_gradient_vector_analysis(args, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    summary.update(plot_gradient_vector_metric(
        'gradient_vector_difference',
        [Path(metric_file) for metric_file in args.standard_gradient_vector_difference_files],
        [Path(metric_file) for metric_file in args.bn_gradient_vector_difference_files],
        output_dir,
    ))
    summary.update(plot_gradient_vector_metric(
        'gradient_difference_over_distance',
        [Path(metric_file) for metric_file in args.standard_gradient_difference_over_distance_files],
        [Path(metric_file) for metric_file in args.bn_gradient_difference_over_distance_files],
        output_dir,
    ))
    summary.update(plot_gradient_vector_metric(
        'gradient_cosine_similarity',
        [Path(metric_file) for metric_file in args.standard_gradient_cosine_files],
        [Path(metric_file) for metric_file in args.bn_gradient_cosine_files],
        output_dir,
    ))
    with open(output_dir / 'full_gradient_vector_analysis.json', 'w', encoding='utf-8') as file:
        json.dump(summary, file, indent=2)
    return summary


def run(args):
    # Train your model
    # feel free to modify
    output_dir = Path(args.output_dir) / args.run_name
    best_model_path = output_dir / 'weights' / f'best_{args.model}.pt'

    if args.plot_landscape_only:
        output_dir.mkdir(parents=True, exist_ok=True)
        if args.landscape_output is not None:
            landscape_output = Path(args.landscape_output)
        else:
            landscape_output = output_dir / 'loss_landscape.png'
        landscape_output.parent.mkdir(parents=True, exist_ok=True)
        summary = plot_loss_landscape_from_files(
            [Path(loss_file) for loss_file in args.standard_loss_files],
            [Path(loss_file) for loss_file in args.bn_loss_files],
            landscape_output,
        )
        print(json.dumps(summary, indent=2))
        return

    if args.plot_gradient_analysis_only:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = plot_gradient_envelope(
            [Path(grad_file) for grad_file in args.standard_grad_files],
            [Path(grad_file) for grad_file in args.bn_grad_files],
            output_dir,
        )
        print(json.dumps(summary, indent=2))
        return

    if args.plot_full_gradient_vector_analysis_only:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = plot_full_gradient_vector_analysis(args, output_dir)
        print(json.dumps(summary, indent=2))
        return

    set_random_seeds(seed_value=args.seed, device=device)
    model = build_model(args)

    if args.weights_path is not None:
        weights_path = Path(args.weights_path)
    else:
        weights_path = best_model_path

    if args.inspect_only:
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model.to(device)
        insight_summary = create_network_insights(
            model,
            val_loader,
            device,
            output_dir,
            max_samples=args.insight_samples,
        )
        print(json.dumps(insight_summary, indent=2))
        return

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
        record_full_gradient_metrics=args.record_full_gradient_metrics,
    )
    elapsed_seconds = time.time() - start_time

    insight_summary = None
    if args.plot_insights:
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        model.to(device)
        insight_summary = create_network_insights(
            model,
            val_loader,
            device,
            output_dir,
            max_samples=args.insight_samples,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(output_dir / 'loss.txt', np.asarray(result['losses_list'], dtype=object), fmt='%s')
    np.savetxt(output_dir / 'grads.txt', np.asarray(result['grads'], dtype=object), fmt='%s')
    if args.record_full_gradient_metrics:
        np.savetxt(output_dir / 'gradient_vector_differences.txt', np.asarray(result['gradient_vector_differences'], dtype=object), fmt='%s')
        np.savetxt(output_dir / 'gradient_cosine_similarities.txt', np.asarray(result['gradient_cosine_similarities'], dtype=object), fmt='%s')
        np.savetxt(output_dir / 'gradient_difference_over_distances.txt', np.asarray(result['gradient_difference_over_distances'], dtype=object), fmt='%s')
    summary = {
        'run_name': args.run_name,
        'model': args.model,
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
        'gradient_recording': 'classifier[4].weight.grad norm with fallback to last Linear layer',
        'full_gradient_metrics_recorded': args.record_full_gradient_metrics,
    }
    if insight_summary is not None:
        summary['insights'] = insight_summary
    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as file:
        json.dump(summary, file, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description='Train VGG_A_Light baseline on CIFAR-10.')
    parser.add_argument('--run-name', default='vgg_a_light_baseline')
    parser.add_argument('--model', choices=['vgg_a_light', 'vgg_a', 'vgg_batchnorm'], default='vgg_a_light')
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
    parser.add_argument('--plot-insights', action='store_true')
    parser.add_argument('--inspect-only', action='store_true')
    parser.add_argument('--weights-path', default=None)
    parser.add_argument('--insight-samples', type=int, default=16)
    parser.add_argument('--plot-landscape-only', action='store_true')
    parser.add_argument('--standard-loss-files', nargs='*', default=[])
    parser.add_argument('--bn-loss-files', nargs='*', default=[])
    parser.add_argument('--landscape-output', default=None)
    parser.add_argument('--plot-gradient-analysis-only', action='store_true')
    parser.add_argument('--standard-grad-files', nargs='*', default=[])
    parser.add_argument('--bn-grad-files', nargs='*', default=[])
    parser.add_argument('--plot-full-gradient-vector-analysis-only', action='store_true')
    parser.add_argument('--record-full-gradient-metrics', action='store_true')
    parser.add_argument('--standard-gradient-vector-difference-files', nargs='*', default=[])
    parser.add_argument('--bn-gradient-vector-difference-files', nargs='*', default=[])
    parser.add_argument('--standard-gradient-difference-over-distance-files', nargs='*', default=[])
    parser.add_argument('--bn-gradient-difference-over-distance-files', nargs='*', default=[])
    parser.add_argument('--standard-gradient-cosine-files', nargs='*', default=[])
    parser.add_argument('--bn-gradient-cosine-files', nargs='*', default=[])
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
