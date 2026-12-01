"""Copy trained models (no maps, no conditions) from one result tree into a new one.

For runs that reuse a trained model but make their own maps, e.g. the IG-reference KAR
study (2026-10-28): the pipeline then finds a trained model in the new tree, so its base
job regenerates the maps only and never retrains. Refuses to overwrite an existing model.

    python -m experiments.common.seed_model_tree --src $SRFAMAP_RESULTS/results_x_logit/x_logit \
        --dst $SRFAMAP_RESULTS/results_ig_references/x_ref3 --splits 0
"""
import argparse
import os
import shutil

MODEL_FILES = ('weights.pth', 'test.json', 'validation.json', 'seed.json', 'feature_version.json',
               'features_cache.pt', 'test_features_cache.pt', 'mean_cache.pt', 'std_cache.pt')
# A model trained on folds has this too, and its later steps need the rows it holds.
FOLDS_FILE = 'folds.json'


def seed(src, dst, splits):
    for s in splits:
        a, b = os.path.join(src, str(s)), os.path.join(dst, str(s))
        missing = [f for f in MODEL_FILES if not os.path.exists(os.path.join(a, f))]
        if missing:
            raise FileNotFoundError(f'{a}: missing {missing}')
        if os.path.exists(os.path.join(b, 'weights.pth')):
            raise FileExistsError(f'{b} already holds a model')
        os.makedirs(os.path.join(b, 'maps'), exist_ok=True)
        for f in MODEL_FILES:
            shutil.copy2(os.path.join(a, f), os.path.join(b, f))
        if os.path.exists(os.path.join(a, FOLDS_FILE)):
            shutil.copy2(os.path.join(a, FOLDS_FILE), os.path.join(b, FOLDS_FILE))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--src', required=True)
    parser.add_argument('--dst', required=True)
    parser.add_argument('--splits', default='0')
    args = parser.parse_args()
    splits = [int(s) for s in args.splits.split(',')]
    seed(os.path.expanduser(args.src), os.path.expanduser(args.dst), splits)
    print(f'seeded {args.dst}: splits {splits}')


if __name__ == '__main__':
    main()
