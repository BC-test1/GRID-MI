"""Run CBraMod downstream fine-tuning for the four MI tasks.

The configured MI tasks use train_for_multiclass with cross-entropy loss,
including the two-class datasets. This path evaluates the final-epoch model."""
import sys as _sys
from pathlib import Path as _Path

_repo_root = _Path(__file__).resolve().parents[1]
if str(_repo_root) not in _sys.path:
    _sys.path.insert(0, str(_repo_root))
import paths as _paths
from selection_io import load_selected_indices, TRAINING_METHODS
import warnings
import threadpoolctl
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import torch.multiprocessing as mp
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix, cohen_kappa_score
from torch.nn import CrossEntropyLoss
from tqdm import tqdm
import argparse
import csv
import random
from models.cbramod_classifier import CBraModClassifier
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from sklearn.model_selection import train_test_split
import os
import sys
import pandas as pd
import numpy as np
from data.mi_dataset import EEGDataset
from sklearn import set_config
from data.evaluation_protocols import circular_chronological_split, ea_align_train_test


def setup_cpu_environment(cpu_threads=2, max_processes=1, memory_mb=1024):
    global _cpu_setup_done
    if globals().get('_cpu_setup_done', False):
        return True
    _cpu_setup_done = True
    print('=' * 60)
    print('CPU/Memory limit environment setup')
    print(f'CPU threads: {cpu_threads}')
    print(f'Max processes: {max_processes}')
    print(f'Memory limit: {memory_mb} MB')
    print('=' * 60)
    os.environ.update(
        {
            'OMP_NUM_THREADS': str(cpu_threads),
            'MKL_NUM_THREADS': str(cpu_threads),
            'OPENBLAS_NUM_THREADS': str(cpu_threads),
            'VECLIB_MAXIMUM_THREADS': str(cpu_threads),
            'NUMEXPR_NUM_THREADS': str(cpu_threads),
            'LOKY_MAX_CPU_COUNT': str(max_processes),
            'JOBLIB_START_METHOD': 'fork',
            'SKLEARN_WORKING_MEMORY': str(memory_mb),
            'MKL_DEBUG_CPU_TYPE': '5',
            'TF_NUM_INTRAOP_THREADS': str(cpu_threads),
            'TF_NUM_INTEROP_THREADS': '1',
            'TF_CPP_MIN_LOG_LEVEL': '2',
        }
    )
    if hasattr(torch, 'set_num_threads'):
        try:
            torch.set_num_threads(cpu_threads)
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        print(f'PyTorch threads: {torch.get_num_threads()}')
    set_config(
        assume_finite=True, working_memory=memory_mb, display='text', print_changed_only=True
    )
    print('scikit-learn configured')
    try:
        if hasattr(threadpoolctl, 'ThreadpoolController'):
            controller = threadpoolctl.ThreadpoolController()
            controller.limit(limits=cpu_threads, user_api='blas')
            controller.limit(limits=cpu_threads, user_api='openmp')
        else:
            threadpoolctl.threadpool_limits(limits=cpu_threads)
    except Exception as error:
        warnings.warn(f'Unable to apply native thread limits: {error}', RuntimeWarning)
    print('threadpoolctl configured')
    warnings.filterwarnings('ignore', category=UserWarning)
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    print('=' * 60)
    return True


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def _configure_dataset(params, dataset_name):
    params.downstream_dataset = dataset_name
    if dataset_name == 'BNCI2014_001':
        params.dataset_name = 'BNCI2014_001'
        params.num_of_classes = 2
        params.sub_num = 9
        params.subject_ids = list(range(9))
    elif dataset_name == 'BNCI2014_001-4':
        params.dataset_name = 'BNCI2014_001-4'
        params.num_of_classes = 4
        params.sub_num = 9
        params.subject_ids = list(range(9))
    elif dataset_name == 'BNCI2014_004':
        params.dataset_name = 'BNCI2014_004'
        params.num_of_classes = 2
        params.sub_num = 9
        params.subject_ids = list(range(9))
    elif dataset_name == 'BNCI2015_001':
        params.dataset_name = 'BNCI2015_001'
        params.num_of_classes = 2
        params.sub_num = 12
        params.subject_ids = list(range(12))
    else:
        raise NotImplementedError(f'No dataset config for {dataset_name}')
    return params


def _dataset_subject_ids(params):
    return list(getattr(params, 'subject_ids', range(params.sub_num)))


def _train_task_worker(gpu_id, params_dict, task_queue):
    torch.cuda.set_device(gpu_id)
    setup_cpu_environment()
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    print(f'[GPU {gpu_id}] worker_pid={os.getpid()}, parent_pid={os.getppid()}', flush=True)
    for (dataset_name, percent) in iter(task_queue.get, None):
        params = argparse.Namespace(**params_dict)
        params.device = [gpu_id]
        _configure_dataset(params, dataset_name)
        params.percent = percent
        params.val_split = 1.0 - percent / 100.0
        print(f'[GPU {gpu_id}] start dataset={dataset_name}, percent={percent}', flush=True)
        results = []
        for seed_offset in range(params.num_exp):
            params.seed = seed_offset + 666
            setup_seed(params.seed)
            subject_results = {}
            for params.subject in _dataset_subject_ids(params):
                print(f'[GPU {gpu_id}] {params}')
                load_dataset = MIDataLoaderBuilder(params)
                data_loader = load_dataset.get_data_loader()
                model = CBraModClassifier(params)
                t = CBraModTrainer(params, data_loader, model)
                (acc, kappa, f1) = t.train_for_multiclass()
                subject_results[params.subject] = acc
                del t, model, data_loader, load_dataset
                torch.cuda.empty_cache()
            results.append([params.seed] + list(subject_results.values()))
        save_results_acc(results, params)
        print(f'[GPU {gpu_id}] finish dataset={dataset_name}, percent={percent}', flush=True)


def save_results_acc(results, params):
    """Save experiment results to CSV file"""
    subject_ids = _dataset_subject_ids(params)
    save_dir = f"{_paths.RUNTIME_ROOT + '/results/cbramod/'}{params.subject_mode}/{params.downstream_dataset}"
    os.makedirs(save_dir, exist_ok=True)
    filename = os.path.join(
        save_dir,
        f'{params.downstream_dataset}_CBraMod_{params.sample_mode}_percent{params.percent}_batchsize{params.batch_size}.csv',
    )
    columns = ['Seed'] + [f'Subject_{subject}_Acc' for subject in subject_ids]
    results_df = pd.DataFrame(results, columns=columns)
    results_df['Seed_Avg_Acc'] = results_df.iloc[:, 1:].mean(axis=1)
    subject_avg = results_df.iloc[:, 1:-1].mean(axis=0)
    seed_avg = results_df['Seed_Avg_Acc'].mean()
    summary_row = ['Average'] + subject_avg.tolist() + [seed_avg]
    results_df.loc[len(results_df)] = summary_row
    results_df.to_csv(filename, index=False)
    print(f'Results saved to {filename}')


class MIDataLoaderBuilder(object):

    """Prepare the candidate pool, selected subset, and held-out test loaders."""

    def __init__(self, params):
        self.params = params

    def get_data_loader(self, distributed=False, rank=0, world_size=1):
        """Align the complete candidate pool before resolving the selected subset S.

        Within-subject train/test partitions share the training-pool EA fit;
        cross-subject source and target pools have separate fits in EEGDataset.
        This CBraMod protocol differs from MIRepNet's selected-subset source EA.
        """
        params = self.params
        if params.downstream_dataset in [
            'BNCI2014_001',
            'BNCI2014_001-4',
            'BNCI2015_001',
            'BNCI2014_004',
        ]:
            if params.subject_mode == 'within':
                params.sub = [params.subject]
                params.defer_ea = True
                dataset = EEGDataset(args=params)
                (train_set, test_set) = circular_chronological_split(
                    dataset,
                    params.seed,
                    context=f'dataset={params.downstream_dataset}, subject={params.subject}',
                )
                (train_set, test_set, _) = ea_align_train_test(train_set, test_set)
            elif params.subject_mode == 'cross':
                params.defer_ea = False
                params.sub = [params.subject]
                test_set = EEGDataset(args=params)
                params.sub = [i for i in range(params.sub_num) if i != params.subject]
                train_set = EEGDataset(args=params)
        if params.sample_mode == 'random':
            if params.percent == 100:
                train_data = train_set
            else:
                (train_data, _) = train_test_split(
                    train_set, test_size=params.val_split, random_state=params.seed
                )
        else:
            # Each baseline shares the candidate row order and downstream training protocol.
            selected_indices = load_selected_indices(
                'cbramod',
                params.sample_mode,
                params.subject_mode,
                params.downstream_dataset,
                params.subject,
                params.percent,
                params.seed,
                len(train_set),
                temperature=params.temperature,
            )
            train_data = Subset(train_set, selected_indices)
        print(f'train_shape: {len(train_data)}, test_shape: {len(test_set)}')
        train_sampler = None
        if distributed:
            train_sampler = DistributedSampler(
                train_data, num_replicas=world_size, rank=rank, shuffle=True
            )
        data_loader = {
            'train': DataLoader(
                train_data,
                batch_size=self.params.batch_size,
                shuffle=train_sampler is None,
                sampler=train_sampler,
            ),
            'test': DataLoader(test_set, batch_size=self.params.batch_size, shuffle=False),
        }
        return data_loader


class CBraModEvaluator:
    def __init__(self, params, data_loader):
        self.params = params
        self.data_loader = data_loader

    @torch.no_grad()
    def get_metrics_for_multiclass(self, model):
        """Return balanced accuracy, kappa, weighted F1 and the confusion matrix.

        Balanced accuracy and weighted F1 use a 0-to-1 scale. The saved Acc
        field is balanced accuracy, not MIRepNet's ordinary accuracy percentage.
        """
        model.eval()
        device = next(model.parameters()).device
        truths = []
        preds = []
        for (x, y) in tqdm(self.data_loader, mininterval=1):
            x = x.to(device)
            y = y.to(device)
            (_, pred) = model(x)
            pred_y = torch.max(pred, dim=-1)[1]
            truths += y.cpu().reshape(-1).numpy().tolist()
            preds += pred_y.cpu().reshape(-1).numpy().tolist()
        truths = np.array(truths)
        preds = np.array(preds)
        acc = balanced_accuracy_score(truths, preds)
        f1 = f1_score(truths, preds, average='weighted')
        kappa = cohen_kappa_score(truths, preds)
        cm = confusion_matrix(truths, preds)
        return (acc, kappa, f1, cm)


class CBraModTrainer(object):

    """Fine-tune the pretrained backbone and task classifier."""

    def __init__(self, params, data_loader, model, rank=0, world_size=1):
        self.params = params
        self.data_loader = data_loader
        self.rank = rank
        self.world_size = world_size
        self.test_eval = CBraModEvaluator(params, self.data_loader['test'])
        device_id = self.params.device[rank]
        model = model.cuda(device_id)
        if world_size > 1:
            self.model = DDP(model, device_ids=[device_id], find_unused_parameters=True)
        else:
            self.model = model
        self.criterion = CrossEntropyLoss(label_smoothing=self.params.label_smoothing).cuda(
            device_id
        )
        backbone_params = []
        other_params = []
        for (name, param) in self.model.named_parameters():
            if 'backbone' in name:
                backbone_params.append(param)
                if self.params.frozen:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
            else:
                other_params.append(param)
        if self.params.optimizer == 'AdamW':
            if self.params.multi_lr:
                self.optimizer = torch.optim.AdamW(
                    [
                        {'params': backbone_params, 'lr': self.params.lr},
                        {
                            'params': other_params,
                            'lr': 0.001 * (self.params.batch_size / 256) ** 0.5,
                        },
                    ],
                    weight_decay=self.params.weight_decay,
                )
            else:
                self.optimizer = torch.optim.AdamW(
                    self.model.parameters(),
                    lr=self.params.lr,
                    weight_decay=self.params.weight_decay,
                )
        elif self.params.multi_lr:
            self.optimizer = torch.optim.SGD(
                [
                    {'params': backbone_params, 'lr': self.params.lr},
                    {'params': other_params, 'lr': self.params.lr * 5},
                ],
                momentum=0.9,
                weight_decay=self.params.weight_decay,
            )
        else:
            self.optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=self.params.lr,
                momentum=0.9,
                weight_decay=self.params.weight_decay,
            )
        self.data_length = len(self.data_loader['train'])
        self.optimizer_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.params.epochs * self.data_length, eta_min=1e-06
        )

    def train_for_multiclass(self):
        """Train with cross-entropy and evaluate the final-epoch model on D_test.
        
        This is the configured path for all four MI tasks, including two-class tasks."""
        print_interval = max(1, int(self.params.epochs * 0.1))
        device_id = self.params.device[self.rank]
        for epoch in range(self.params.epochs):
            self.model.train()
            if (
                self.world_size > 1
                and hasattr(self.data_loader['train'], 'sampler')
                and hasattr(self.data_loader['train'].sampler, 'set_epoch')
            ):
                self.data_loader['train'].sampler.set_epoch(epoch)
            train_correct = 0
            train_total = 0
            for (x, y) in self.data_loader['train']:
                self.optimizer.zero_grad()
                x = x.cuda(device_id)
                y = y.cuda(device_id)
                (_, pred) = self.model(x)
                loss = self.criterion(pred, y)
                (_, predicted) = torch.max(pred, 1)
                train_correct += (predicted == y).sum().item()
                train_total += y.size(0)
                loss.backward()
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params.clip_value)
                self.optimizer.step()
                self.optimizer_scheduler.step()
            if self.rank == 0:
                if (epoch + 1) % print_interval == 0 or epoch == self.params.epochs - 1:
                    acc = train_correct / max(train_total, 1)
                    print(
                        f'  Epoch {epoch + 1:{len(str(self.params.epochs))}d}/{self.params.epochs}  Train Acc: {acc:.4f}',
                        flush=True,
                    )
        if self.rank == 0:
            with torch.no_grad():
                (acc, kappa, f1, cm) = self.test_eval.get_metrics_for_multiclass(self.model)
                print(
                    f'  Test: seed={self.params.seed} acc={acc:.4f} kappa={kappa:.4f} f1={f1:.4f}',
                    flush=True,
                )
            return (acc, kappa, f1)
        return (0, 0, 0)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    parser = argparse.ArgumentParser(description='CBraMod downstream fine-tuning')
    parser.add_argument('--epochs', type=int, default=50, help='number of epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='batch size for training')
    parser.add_argument('--lr', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='weight decay')
    parser.add_argument(
        '--optimizer', type=str, default='AdamW', choices=['AdamW', 'SGD'], help='Optimizer'
    )
    parser.add_argument('--clip_value', type=float, default=1, help='clip_value')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument(
        '--classifier',
        type=str,
        default='all_patch_reps_onelayer',
        help='[all_patch_reps, all_patch_reps_twolayer, all_patch_reps_onelayer, avgpooling_patch_reps]',
    )
    parser.add_argument('--label_smoothing', type=float, default=0.1, help='label_smoothing')
    parser.add_argument(
        '--multi_lr', action=argparse.BooleanOptionalAction, default=True, help='multi_lr'
    )
    parser.add_argument(
        '--frozen', action=argparse.BooleanOptionalAction, default=False, help='frozen'
    )
    parser.add_argument(
        '--use_pretrained_weights',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='use_pretrained_weights',
    )
    parser.add_argument(
        '--foundation_dir', type=str, default=_paths.CBRAMOD_WEIGHTS, help='foundation_dir'
    )
    parser.add_argument(
        '--model', default='cbramod', choices=['cbramod'], help='Backbone identifier'
    )
    parser.add_argument(
        '--subject_mode',
        type=str,
        default='within',
        choices=['within', 'cross'],
        help='Evaluation protocol',
    )
    parser.add_argument(
        '--device',
        type=int,
        nargs='+',
        default=[0],
        help='GPU ID(s). Single (e.g. --device 0) or multiple (e.g. --device 0 1 2 3)',
    )
    parser.add_argument(
        '--only_dataset',
        choices=['BNCI2014_001', 'BNCI2014_001-4', 'BNCI2015_001', 'BNCI2014_004'],
        default=None,
        help='Run only one dataset task (used by the dynamic GPU scheduler).',
    )
    parser.add_argument(
        '--only_percent',
        type=int,
        default=None,
        help='Run only one sampling percentage (used by the dynamic GPU scheduler).',
    )
    parser.add_argument(
        '--skip_existing',
        action='store_true',
        help='Skip dataset/percent tasks whose result CSV already contains all requested seeds.',
    )
    parser.add_argument('--num_exp', type=int, default=10, help='Number of experiment repetitions')
    parser.add_argument(
        '--sample_mode',
        default='grid_mi',
        choices=TRAINING_METHODS,
        help='GRID-MI, a manuscript baseline, or random/full-data reference',
    )
    parser.add_argument(
        '--temperature',
        default=0.04,
        type=float,
        help='ActiveFT index filename temperature (default: 0.04)',
    )
    params = parser.parse_args()
    setup_cpu_environment()
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    if params.sample_mode == 'random':
        percent_list = (
            [100, 30, 10, 5, 2, 1] if params.subject_mode == 'cross' else [100, 30, 10, 5]
        )
    elif params.subject_mode == 'cross':
        percent_list = [30, 10, 5, 2, 1]
    else:
        percent_list = [30, 10, 5]
    if params.only_percent is not None:
        percent_list = [params.only_percent]
    datasets = ['BNCI2014_001', 'BNCI2014_001-4', 'BNCI2015_001', 'BNCI2014_004']
    if params.only_dataset is not None:
        datasets = [params.only_dataset]
    percent_queue = sorted(percent_list, reverse=True)

    def result_path(dataset_name, pct):
        return os.path.join(
            _paths.RUNTIME_ROOT + '/results/cbramod',
            params.subject_mode,
            dataset_name,
            f'{dataset_name}_CBraMod_{params.sample_mode}_percent{pct}_batchsize{params.batch_size}.csv',
        )

    def result_is_complete(path):
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            return False
        try:
            with open(path, newline='', encoding='utf-8-sig') as result_file:
                rows = list(csv.reader(result_file))
        except (OSError, csv.Error):
            return False
        if len(rows) < params.num_exp + 2 or not rows[0] or rows[0][0] != 'Seed':
            return False
        seed_values = {row[0].strip() for row in rows[1:] if row}
        expected = {str(seed) for seed in range(666, 666 + params.num_exp)}
        return expected.issubset(seed_values) and 'Average' in seed_values

    all_tasks = [(dataset_name, pct) for pct in percent_queue for dataset_name in datasets]
    if params.skip_existing:
        tasks = []
        for (dataset_name, pct) in all_tasks:
            path = result_path(dataset_name, pct)
            if result_is_complete(path):
                print(f'[SKIP existing] dataset={dataset_name}, percent={pct}: {path}', flush=True)
            else:
                tasks.append((dataset_name, pct))
    else:
        tasks = all_tasks
    if not tasks:
        print('All requested tasks already have complete result CSV files.', flush=True)
        sys.exit(0)
    worker_gpu_ids = params.device[: min(len(params.device), len(tasks))]
    n_gpus = len(worker_gpu_ids)
    task_queue = mp.Queue()
    for task in tasks:
        task_queue.put(task)
    for _ in range(n_gpus):
        task_queue.put(None)
    print(f'Total tasks: {len(tasks)}', flush=True)
    print(f'GPUs: {worker_gpu_ids}', flush=True)
    for (dataset_name, pct) in tasks:
        print(f'Queued dataset={dataset_name}, percent={pct}', flush=True)
    if n_gpus > 1:
        processes = []
        for rank in range(n_gpus):
            gpu_id = worker_gpu_ids[rank]
            p = mp.Process(
                target=_train_task_worker, args=(gpu_id, vars(params).copy(), task_queue)
            )
            p.start()
            processes.append(p)
        for p in processes:
            p.join()
        failed = [p.exitcode for p in processes if p.exitcode != 0]
        if failed:
            incomplete = [
                (dataset_name, pct)
                for (dataset_name, pct) in all_tasks
                if not result_is_complete(result_path(dataset_name, pct))
            ]
            if incomplete:
                raise RuntimeError(
                    f'{len(failed)} worker process(es) failed, exit codes: {failed}; incomplete tasks: {incomplete}'
                )
            print(
                f'[WARN] {len(failed)} worker process(es) failed, but every result CSV is complete; continuing.',
                flush=True,
            )
    else:
        _train_task_worker(worker_gpu_ids[0], vars(params).copy(), task_queue)
    print('Done!!!!!')
