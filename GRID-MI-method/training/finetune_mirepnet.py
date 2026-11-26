"""Run MIRepNet downstream fine-tuning across subjects, budgets, and repetitions.

The GRID-MI setting trains on selected candidate-pool indices and evaluates
the final-epoch model on the held-out test set (Section IV-A)."""
import sys as _sys
from pathlib import Path as _Path

_repo_root = _Path(__file__).resolve().parents[1]
if str(_repo_root) not in _sys.path:
    _sys.path.insert(0, str(_repo_root))
import paths as _paths
from selection_io import TRAINING_METHODS
from datetime import datetime
import argparse
import csv
import multiprocessing
import os
import sys
import warnings

CPU_THREADS = 2
MAX_PROCESSES = 1
MEMORY_MB = 1024
DATALOADER_NUM_WORKERS = 0


def _apply_cpu_env_vars(cpu_threads=CPU_THREADS, max_processes=MAX_PROCESSES, memory_mb=MEMORY_MB):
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


_apply_cpu_env_vars()
import torch
from training.mirepnet_trainer import run_experiment

try:
    import threadpoolctl
except ImportError:
    threadpoolctl = None
try:
    from sklearn import set_config
except ImportError:
    set_config = None


def setup_cpu_environment(
    cpu_threads=CPU_THREADS, max_processes=MAX_PROCESSES, memory_mb=MEMORY_MB
):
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
    _apply_cpu_env_vars(cpu_threads, max_processes, memory_mb)
    if hasattr(torch, 'set_num_threads'):
        try:
            torch.set_num_threads(cpu_threads)
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        print(f'PyTorch threads: {torch.get_num_threads()}', flush=True)
    if set_config is not None:
        set_config(
            assume_finite=True, working_memory=memory_mb, display='text', print_changed_only=True
        )
        print('scikit-learn configured', flush=True)
    if threadpoolctl is not None:
        try:
            if hasattr(threadpoolctl, 'ThreadpoolController'):
                controller = threadpoolctl.ThreadpoolController()
                controller.limit(limits=cpu_threads, user_api='blas')
                controller.limit(limits=cpu_threads, user_api='openmp')
            else:
                threadpoolctl.threadpool_limits(limits=cpu_threads)
        except Exception as error:
            warnings.warn(f'Unable to apply native thread limits: {error}', RuntimeWarning)
        print('threadpoolctl configured', flush=True)
    warnings.filterwarnings('ignore', category=UserWarning)
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    print('=' * 60, flush=True)
    return True


def parse_args():
    """Parse command line arguments with all hyperparameters"""
    parser = argparse.ArgumentParser(
        description='EEG Classification with Configurable Hyperparameters'
    )
    parser.add_argument(
        '--dataset_name',
        default='BNCI2014_004',
        help='EEG dataset name BNCI2014_001, BNCI2014_001-4, BNCI2015_001, BNCI2014_004',
    )
    parser.add_argument('--model_name', default='mirepnet', help='Model identifier')
    parser.add_argument('--model', default='mirepnet', help='Model identifier')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-06, help='Weight decay')
    parser.add_argument(
        '--optimizer',
        choices=['adam', 'sgd'],
        default='adam',
        help='Optimizer to use (adam or sgd)',
    )
    parser.add_argument('--momentum', type=float, default=0.9, help='Momentum for SGD optimizer')
    parser.add_argument(
        '--scheduler',
        choices=['cosine', 'step', 'none'],
        default='cosine',
        help='Learning rate scheduler',
    )
    parser.add_argument('--step_size', type=int, default=30, help='Step size for step LR scheduler')
    parser.add_argument('--gamma', type=float, default=0.1, help='Gamma for step LR scheduler')
    parser.add_argument('--emb_size', type=int, default=256, help='Embedding size for the model')
    parser.add_argument('--depth', type=int, default=6, help='Number of transformer layers')
    parser.add_argument('--num_classes', type=int, default=2, help='Number of output classes')
    parser.add_argument(
        '--num_workers',
        type=int,
        default=DATALOADER_NUM_WORKERS,
        help='Number of workers for data loading',
    )
    parser.add_argument(
        '--val_split',
        type=float,
        default=0.7,
        help='Unselected fraction for random sampling; derived from the budget',
    )
    parser.add_argument(
        '--percent', default=30, type=float, help='Selected percentage of the candidate pool'
    )
    parser.add_argument('--num_exp', type=int, default=10, help='Number of experiment repetitions')
    parser.add_argument(
        '--temperature',
        default=0.04,
        type=float,
        help='ActiveFT index filename temperature (default: 0.04)',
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
    parser.add_argument(
        '--pretrain_path', default=_paths.MIREPNET_WEIGHTS, help='Path to pretrained model weights'
    )
    parser.add_argument(
        '--subject_mode',
        type=str,
        default='within',
        choices=['within', 'cross'],
        help='Evaluation protocol',
    )
    parser.add_argument(
        '--sample_mode',
        default='grid_mi',
        choices=TRAINING_METHODS,
        help='GRID-MI, a manuscript baseline, or random/full-data reference',
    )
    return parser.parse_args()


def _result_path(args, dataset_name, percent):
    return os.path.join(
        _paths.RUNTIME_ROOT + '/results/mirepnet',
        args.subject_mode,
        f'{dataset_name}_{args.model_name}_select({args.sample_mode})_percent{percent}_batchsize{args.batch_size}.csv',
    )


def _result_is_complete(path, num_exp):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return False
    try:
        with open(path, newline='', encoding='utf-8-sig') as result_file:
            rows = list(csv.reader(result_file))
    except (OSError, csv.Error):
        return False
    if len(rows) < num_exp + 2 or not rows[0] or rows[0][0] != 'Seed':
        return False
    seed_values = {row[0].strip() for row in rows[1:] if row}
    expected = {str(seed) for seed in range(666, 666 + num_exp)}
    return expected.issubset(seed_values) and 'Average' in seed_values


def _log_path(args):
    experiment_time = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    if args.subject_mode == 'within':
        log_dir = _paths.RUNTIME_ROOT + '/logs/mirepnet'
    elif args.subject_mode == 'cross':
        log_dir = _paths.RUNTIME_ROOT + '/logs/mirepnet/cross'
    else:
        raise ValueError('subject_mode must be "within" or "cross"')
    os.makedirs(log_dir, exist_ok=True)
    return os.path.join(
        log_dir,
        f'{args.dataset_name}_{args.model_name}_select({args.sample_mode})_percent{args.percent}_temperature{args.temperature}_{experiment_time}_log.txt',
    )


def _run_one_task(args, dataset_name, percent, gpu_id):
    args.device = [gpu_id]
    args.dataset_name = dataset_name
    args.percent = percent
    args.val_split = 1.0 - percent / 100.0
    args.num_workers = DATALOADER_NUM_WORKERS
    args.sub_num = 0
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
    print(f'[GPU {gpu_id}] start dataset={dataset_name}, percent={percent}', flush=True)
    log_path = _log_path(args)
    with open(log_path, 'w') as log_file:
        log_message = '\n'.join(
            ('%s: %s' % (k, str(v)) for (k, v) in sorted(dict(vars(args)).items()))
        )
        log_file.write(log_message + '\n')
        run_experiment(args, log_file)
    print(f'[GPU {gpu_id}] finish dataset={dataset_name}, percent={percent}', flush=True)


def _train_task_worker(gpu_id, args_dict, task_queue):
    setup_cpu_environment()
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
    print(f'[GPU {gpu_id}] worker_pid={os.getpid()}, parent_pid={os.getppid()}', flush=True)
    for (dataset_name, percent) in iter(task_queue.get, None):
        args = argparse.Namespace(**args_dict)
        _run_one_task(args, dataset_name, percent, gpu_id)


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    print('Starting EEG Classification with Configurable Hyperparameters\n')
    args = parse_args()
    setup_cpu_environment()
    datasets = ['BNCI2014_001', 'BNCI2014_001-4', 'BNCI2015_001', 'BNCI2014_004']
    if args.only_dataset is not None:
        datasets = [args.only_dataset]
    if args.sample_mode == 'random':
        percent = [100, 30, 10, 5, 2, 1] if args.subject_mode == 'cross' else [100, 30, 10, 5]
    elif args.subject_mode == 'cross':
        percent = [30, 10, 5, 2, 1]
    else:
        percent = [30, 10, 5]
    if args.only_percent is not None:
        percent = [args.only_percent]
    gpu_ids = args.device if isinstance(args.device, list) else [args.device]
    percent_queue = sorted(percent, reverse=True)
    all_tasks = [(dataset_name, pct) for pct in percent_queue for dataset_name in datasets]
    if args.skip_existing:
        tasks = []
        for (dataset_name, pct) in all_tasks:
            result_path = _result_path(args, dataset_name, pct)
            if _result_is_complete(result_path, args.num_exp):
                print(
                    f'[SKIP existing] dataset={dataset_name}, percent={pct}: {result_path}',
                    flush=True,
                )
            else:
                tasks.append((dataset_name, pct))
    else:
        tasks = all_tasks
    if not tasks:
        print('All requested tasks already have complete result CSV files.', flush=True)
        sys.exit(0)
    worker_gpu_ids = gpu_ids[: min(len(gpu_ids), len(tasks))]
    task_queue = multiprocessing.Queue()
    for task in tasks:
        task_queue.put(task)
    for _ in range(len(worker_gpu_ids)):
        task_queue.put(None)
    print(f'Total tasks: {len(tasks)}', flush=True)
    print(f'GPUs: {worker_gpu_ids}', flush=True)
    for (dataset_name, pct) in tasks:
        print(f'Queued dataset={dataset_name}, percent={pct}', flush=True)
    if len(worker_gpu_ids) > 1:
        processes = []
        for gpu_id in worker_gpu_ids:
            p = multiprocessing.Process(
                target=_train_task_worker, args=(gpu_id, vars(args).copy(), task_queue)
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
                if not _result_is_complete(_result_path(args, dataset_name, pct), args.num_exp)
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
        _train_task_worker(worker_gpu_ids[0], vars(args).copy(), task_queue)
