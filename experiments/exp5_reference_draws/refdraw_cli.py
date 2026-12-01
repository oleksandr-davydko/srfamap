"""Run the cv5 CLI with the stratified IG references drawn with another seed (robustness check: IG reference draws).

The reported maps use stratified_indices(labels, seed=0): one training image per class.
This wrapper swaps that seed and otherwise runs statistical_radiomics_saliency_maps.py unchanged.

    python -m experiments.exp5_reference_draws.refdraw_cli <seed> <statistical_radiomics_saliency_maps.py args...>
"""
import os
import runpy
import sys

from experiments import paths

REPO = os.environ.get('SRFAMAP_REPO', paths.REPO)


def main():
    seed = int(sys.argv[1])
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    from radiomics_saliency.engines import saliency_engine as se
    original = se.stratified_indices

    def drawn_with_seed(labels, seed_arg=0):
        chosen = original(labels, seed=seed)
        print(f'[refdraw] stratified references drawn with seed {seed}: {list(map(int, chosen))}', flush=True)
        return chosen

    se.stratified_indices = drawn_with_seed     # set_stratified_references looks it up at call time
    sys.argv = ['statistical_radiomics_saliency_maps.py'] + sys.argv[2:]
    runpy.run_path(os.path.join(REPO, 'statistical_radiomics_saliency_maps.py'), run_name='__main__')


if __name__ == '__main__':
    main()
