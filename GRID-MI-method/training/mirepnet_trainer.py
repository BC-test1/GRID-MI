"""MIRepNet selected-subset training and final-epoch evaluation.

The CLI orchestration lives in finetune_mirepnet.py. Preprocessing shared with
feature extraction lives in data/mirepnet_preprocessing.py. The unselected
candidate complement is not the held-out test set and never selects an epoch.
"""
import os
import paths as _paths
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from selection_io import load_selected_indices
from random_utils import set_mirepnet_seed as set_seed
from data.mi_dataset import EEGDataset
from data.mirepnet_preprocessing import process_and_replace_loader
from data.evaluation_protocols import circular_chronological_split, dataset_to_numpy, fit_ea_matrix
from models.mirepnet import MIRepNet


def train_epoch(model, train_loader, criterion, optimizer, device, scheduler):
    """Perform one downstream training epoch using the selected fine-tuning subset."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for (data, labels) in train_loader:
        (data, labels) = (data.to(device), labels.to(device))
        (_, outputs) = model(data)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        (_, predicted) = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    if scheduler is not None:
        scheduler.step()
    current_lr = optimizer.param_groups[0]['lr']
    epoch_loss = running_loss / len(train_loader)
    accuracy = correct / total * 100
    return (epoch_loss, accuracy, current_lr)


def evaluate_classifier(model, val_loader, criterion, device):
    """Evaluate a supplied loader without gradient updates.
    
    The paper path calls this on D_test only after all training epochs.
    Returns mean batch loss and ordinary accuracy in percent (0 to 100).
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for (data, labels) in val_loader:
            (data, labels) = (data.to(device), labels.to(device))
            (_, outputs) = model(data)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            (_, predicted) = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    epoch_loss = running_loss / len(val_loader)
    accuracy = correct / total * 100
    return (epoch_loss, accuracy)


def run_experiment(args, log_file):
    """Run complete experiment pipeline with configurable hyperparameters"""
    if args.subject_mode == 'within':
        csv_filename = f"{_paths.RUNTIME_ROOT + '/results/mirepnet/within/'}{args.dataset_name}_{args.model_name}_select({args.sample_mode})_percent{args.percent}_batchsize{args.batch_size}.csv"
    elif args.subject_mode == 'cross':
        csv_filename = f"{_paths.RUNTIME_ROOT + '/results/mirepnet/cross/'}{args.dataset_name}_{args.model_name}_select({args.sample_mode})_percent{args.percent}_batchsize{args.batch_size}.csv"
    os.makedirs(os.path.dirname(csv_filename), exist_ok=True)
    results = []
    dataset_subjects = {
        'BNCI2014_001': 9,
        'BNCI2015_001': 12,
        'BNCI2014_004': 9,
        'BNCI2014_001-4': 9,
    }
    args.sub_num = dataset_subjects.get(args.dataset_name, 0)
    if args.dataset_name == 'BNCI2014_001':
        args.num_classes = 2
    elif args.dataset_name == 'BNCI2014_001-4':
        args.num_classes = 4
    elif args.dataset_name == 'BNCI2014_004':
        args.num_classes = 2
    elif args.dataset_name == 'BNCI2015_001':
        args.num_classes = 2
    else:
        raise NotImplementedError
    for seed_offset in range(args.num_exp):
        seed = seed_offset + 666
        set_seed(seed, args.device)
        subject_results = {}
        for subject in range(args.sub_num):
            log_message = f'Starting Subject {subject}: Seed {seed}\n'
            log_file.write(log_message)
            gpu_ids = args.device if isinstance(args.device, list) else [args.device]
            print(f'[GPU {gpu_ids[0]}] {args}', flush=True)
            test_acc = train_subject(args, subject, seed, args.device, log_file)
            subject_results[subject] = test_acc
        results.append([seed] + list(subject_results.values()))
    save_results(results, args.sub_num, csv_filename)


def split_selected_subset(args, dataset, subject, seed):
    """Resolve selected subset S and its complement within the candidate pool.
    
    The returned val_data is the unselected candidate complement, not D_test.
    The MIRepNet paper path does not use it for checkpoint selection."""
    if args.sample_mode == 'random':
        if args.percent == 100:
            train_data = dataset
            val_data = Subset(dataset, [])
        else:
            (train_data, val_data) = train_test_split(
                dataset, test_size=args.val_split, random_state=seed
            )
    else:
        # Each baseline shares the candidate row order and downstream training protocol.
        selected_indices = load_selected_indices(
            'mirepnet',
            args.sample_mode,
            args.subject_mode,
            args.dataset_name,
            subject,
            args.percent,
            seed,
            len(dataset),
            temperature=args.temperature,
        )
        train_data = Subset(dataset, selected_indices)
        selected_set = set(selected_indices)
        val_data = Subset(dataset, [i for i in range(len(dataset)) if i not in selected_set])
    return (train_data, val_data)


def train_subject(args, subject, seed, device, log_file):
    """Fine-tune MIRepNet on selected samples and evaluate the final-epoch model."""
    args.num_workers = 0
    gpu_ids = args.device if isinstance(args.device, list) else [args.device]
    device = torch.device(f'cuda:{gpu_ids[0]}' if torch.cuda.is_available() else 'cpu')
    use_dp = len(gpu_ids) > 1 and torch.cuda.is_available()
    if args.subject_mode == 'within':
        args.sub = [subject]
        dataset = EEGDataset(args=args)
        (train_pool, test_data) = circular_chronological_split(
            dataset, seed, context=f'dataset={args.dataset_name}, subject={subject}'
        )
        (train_pool_np, _) = dataset_to_numpy(train_pool)
        # Fit on the complete candidate pool before restricting training to S.
        within_ea_matrix = fit_ea_matrix(train_pool_np)
        train_data = train_pool
        (train_data, val_data) = split_selected_subset(args, train_data, subject, seed)
    elif args.subject_mode == 'cross':
        args.sub = [subject]
        test_data = EEGDataset(args=args)
        args.sub = [i for i in range(args.sub_num) if i != subject]
        train_data = EEGDataset(args=args)
        # Preserve the original protocol: select S before fitting source EA.
        (train_data, val_data) = split_selected_subset(args, train_data, subject, seed)
    print(
        f'train_shape: {len(train_data)}, unselected_shape: {len(val_data)}, test_shape: {len(test_data)}',
        flush=True,
    )
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    test_loader = DataLoader(
        test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    if args.subject_mode == 'within':
        train_loader = process_and_replace_loader(
            train_loader, ischangechn=True, dataset=args.dataset_name, ea_matrix=within_ea_matrix
        )
        test_loader = process_and_replace_loader(
            test_loader, ischangechn=True, dataset=args.dataset_name, ea_matrix=within_ea_matrix
        )
    else:
        # Fit source EA on S, as in the original cross-subject fine-tuning code.
        train_loader = process_and_replace_loader(
            train_loader, ischangechn=True, dataset=args.dataset_name
        )
        # The held-out target subject uses its own unlabeled EA fit.
        test_loader = process_and_replace_loader(
            test_loader, ischangechn=True, dataset=args.dataset_name
        )
    model = MIRepNet(
        emb_size=args.emb_size,
        depth=args.depth,
        n_classes=args.num_classes,
        pretrainmode=False,
        pretrain=args.pretrain_path,
    ).to(device)
    if use_dp:
        model = torch.nn.DataParallel(model, device_ids=gpu_ids)
    criterion = nn.CrossEntropyLoss()
    if args.optimizer == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == 'sgd':
        optimizer = optim.SGD(
            model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay
        )
    if args.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    else:
        scheduler = None
    print(f'Seed: {seed}, Subject: {subject}', flush=True)
    for epoch in range(args.epochs):
        (train_loss, train_acc, curr_lr) = train_epoch(
            model, train_loader, criterion, optimizer, device, scheduler
        )
        if (epoch + 1) % max(1, args.epochs // 10) == 0:
            print(
                f'  Epoch {epoch + 1:{len(str(args.epochs))}d}/{args.epochs}  Train Acc: {train_acc:.4f}',
                flush=True,
            )
        log_file.write(
            f'Seed: {seed}, Subject: {subject}, Epoch: {epoch + 1}\nTrain Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, LR: {curr_lr:.6f}\n'
        )
    # Final-epoch evaluation: test labels do not choose an epoch or subset.
    (test_loss, final_test_acc) = evaluate_classifier(model, test_loader, criterion, device)
    log_file.write(
        f'Seed: {seed}, Subject: {subject}, Final Test\ntest Loss: {test_loss:.4f}, test Acc: {final_test_acc:.2f}%\n'
    )
    print(f'  Test: seed={seed} acc={final_test_acc:.4f}', flush=True)
    return final_test_acc


def save_results(results, subject_count, filename):
    """Save experiment results to CSV file"""
    columns = ['Seed'] + [f'Subject_{i}_Acc' for i in range(subject_count)]
    results_df = pd.DataFrame(results, columns=columns)
    results_df['Seed_Avg_Acc'] = results_df.iloc[:, 1:].mean(axis=1)
    subject_avg = results_df.iloc[:, 1:-1].mean(axis=0)
    seed_avg = results_df['Seed_Avg_Acc'].mean()
    summary_row = ['Average'] + subject_avg.tolist() + [seed_avg]
    results_df.loc[len(results_df)] = summary_row
    results_df.to_csv(filename, index=False)
    print(f'Results saved to {filename}')
