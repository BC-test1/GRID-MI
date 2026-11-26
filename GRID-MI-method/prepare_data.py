"""Retrieve public MI recordings used to construct the candidate and test pools.

BNCI2014_001 supplies both the two-class and four-class tasks; task-specific
trial selection and preprocessing are implemented in data/mi_dataset.py."""
import argparse

DATASETS = ('BNCI2014_001', 'BNCI2014_004', 'BNCI2015_001')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()
    from data.download_datasets import dataset_to_file

    for dataset in args.datasets:
        dataset_to_file(dataset, True)


if __name__ == '__main__':
    main()
