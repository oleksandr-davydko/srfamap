"""Recompute the completeness diagnostic of one split at other IG step counts (2026-11-10).

completeness.json is written by the saliency step at the map's own step count (32): the first
``--completeness-sample`` test images, with the model, target and reference set of the reported
maps. This reruns exactly that check at each count in --steps and writes
<split>/completeness_s<steps>.json in the same format (summary + settings + per-image records),
so the maps' completeness can be stated at 128 steps without regenerating any map.

Nothing else in the model directory is written: the CLI runs with --step saliency as usual
(no training: the split's weights and caches are reused), but the saliency step is replaced by
the check, and the process exits after it. completeness.json itself is left as it is.

    python -m experiments.diagnostics.completeness_steps [--steps 128] -- <statistical_radiomics_saliency_maps.py
        arguments with --step saliency and the split's usual --completeness-sample>
"""
import argparse
import json
import os
import runpy
import sys

from experiments.paths import CLI, REPO


def main():
    argv = sys.argv[1:]
    if '--' not in argv:
        raise SystemExit('usage: completeness_steps.py [--steps 128] -- <CLI arguments>')
    cut = argv.index('--')
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', default='128')
    args = parser.parse_args(argv[:cut])
    steps = sorted(int(s) for s in args.steps.split(','))
    os.chdir(REPO)
    from radiomics_saliency.engines.saliency_engine import saliency_settings
    from radiomics_saliency.steps import saliency as saliency_step

    def check(images_train, images_dev, images_test, predicted_labels_train, predicted_labels_dev,
              predicted_labels_test, saliency_map_generator, model_path, **kwargs):
        # The same images as the saliency step's own check (steps/saliency.run).
        sample = min(int(kwargs.get('completeness_sample', 16)), images_test.shape[0])
        if sample <= 0:
            raise SystemExit('--completeness-sample is 0: nothing to check')
        g = saliency_map_generator
        for n in steps:
            records = g.compute_completeness(images_test[:sample], predicted_labels_test[:sample], n_steps=n)
            summary = saliency_step.summarize_completeness(records)
            print(f'[{n} steps] completeness over {sample} test images: relative median '
                  f'{summary["median_relative_error"]:.4f}, p90 {summary["p90_relative_error"]:.4f}, '
                  f'share > 0.1 {summary["share_relative_error_above_0.1"]:.3f}', flush=True)
            out = f'{model_path}/completeness_s{n}.json'
            with open(out + '.tmp', 'w') as f:
                json.dump({**summary,
                           **saliency_settings(n, g.attribution_mode, g.eg_samples, g.eg_baseline_offset,
                                               g.share_attributions, g.ig_reference),
                           'sample_size': sample, 'per_image': records}, f, indent=2)
            os.replace(out + '.tmp', out)
        os._exit(0)

    saliency_step.run = check
    sys.argv = ['statistical_radiomics_saliency_maps.py'] + argv[cut + 1:]
    runpy.run_path(CLI, run_name='__main__')
    raise SystemExit('the CLI ended before reaching the saliency step: was --step saliency given?')


if __name__ == '__main__':
    main()
