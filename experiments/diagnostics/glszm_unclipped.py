"""BloodMNIST GLSZM clipping: do the reported SRFAMap maps change if zones of 64+ pixels keep their size?

The classifier's GLSZM has 64 zone-size columns on 64x64 BloodMNIST (glszm_width() = image width),
so every zone of 64 px or more is counted in the last column, and the GLSZM back-projection hands
that column's attribution to all of those zones alike. This check attributes the full GLSZM
instead (all sizes up to 64*64 = 4096) without touching the classifier:

  * x_full = the image's texture-matrix vector with the GLSZM block replaced by the full
    (256, 4096) matrix; clip(x_full) keeps columns 0..62 and sums columns 63.. into column 63.
    clip is linear, so clip(x_full) is bit-identical to the classifier input (checked per image),
    and f(clip(.)) is the reported model.
  * IG of the reported target, margin_target(clip(z)), along the straight path from each
    stratified reference's full vector (the same references, seed 0) to x_full, 32
    Gauss-Legendre steps, averaged over the references -- the reported recipe in a larger space.
    Since clip maps that path onto the reported path, every non-GLSZM attribution equals the
    reported one, and the full attributions of sizes >= 64 of grey level g sum to the reported
    last-column attribution of g (both checked, on --engine-check images per split against
    SaliencyMapGenerator._attribute_batch itself).
  * maps: each family back-projected with its usual rule (shares on: cell / handouts), normalised
    by its max |value| and summed. "reported" = the stored test_saliency_raw.npy (and its
    reproduction from clip(A_full), checked against the stored map); "unclipped" = the same with
    the GLSZM family projected from the (256, 4096) attributions, i.e. each zone takes the cell of
    its true size. All other 13 family maps are identical in the two versions.

Comparison, reported vs unclipped, per image, in four scopes: map in {full SRFAMap, GLSZM family
map alone} x region in {tissue, clipped-zone pixels (members of zones >= 64 px, from the clipped
matrix's last column)}:
  - Spearman and sign agreement over the region's pixels either map attributes
    (experiments.diagnostics.ig_reference_study.rank_agreement on the region);
  - top-10% overlap: the KAR p10 selections (selection._saliency_selection_mask(map, 90, 'postop'))
    of the whole maps, intersected with the region, |A & B| / min(|A|, |B|), with chance
    max(|A|, |B|) / (region pixels either map attributes); on tissue this is exactly
    ig_reference_study.top_overlap;
  - positive-set size change: |pa - pb| / max(pa, 1) (pa = reported, pb = unclipped positives in
    the region), and the signed (pb - pa) / max(pa, 1).
Also the share of the map's absolute mass in clipped-zone pixels, under both versions.

Sample: --n-images random test images per split (np.random.default_rng(--sample-seed + split),
without replacement, sorted). Nothing in the model directory is written; the CLI runs on a copied
model (--step saliency), the train/dev maps are skipped and the process exits after this split.

    python -m experiments.diagnostics.glszm_unclipped split --out DIR --reported <base split>/maps/test_saliency_raw.npy \\
        --split S [--n-images 50] [--sample-seed 0] [--engine-check 3] -- <CLI args, --step saliency>
    python -m experiments.diagnostics.glszm_unclipped aggregate --out ROOT       # ROOT/splits/<s>/ -> ROOT/{summary.json, per_image.csv}
"""
import argparse
import csv
import json
import os
import runpy
import sys
import time

import numpy as np

from experiments import paths

REPO = os.environ.get('SRFAMAP_REPO', paths.REPO)   # code to run (default: this checkout)
SCOPES = [(m, r) for m in ('full', 'glszm') for r in ('tissue', 'clipped')]
STAT_KEYS = ('spearman', 'sign_agreement', 'top10_overlap', 'top10_chance', 'pos_size_rel_change',
             'pos_size_signed_change')


def region_stats(a, b, region):
    """Reported map a vs unclipped map b of one image, restricted to the boolean region."""
    from radiomics_saliency.engines.selection import _saliency_selection_mask
    from experiments.diagnostics.ig_reference_study import rank_agreement
    attributed = region & ((a != 0) | (b != 0))
    rho, sign = rank_agreement(np.where(region, a, 0), np.where(region, b, 0))
    sa = _saliency_selection_mask(a, 90, 'postop') & region
    sb = _saliency_selection_mask(b, 90, 'postop') & region
    na, nb, n = int(sa.sum()), int(sb.sum()), int(attributed.sum())
    if min(na, nb) == 0 or n == 0:
        ov, ch = float('nan'), float('nan')
    else:
        ov, ch = float((sa & sb).sum()) / min(na, nb), max(na, nb) / n
    pa, pb = int(((a > 0) & region).sum()), int(((b > 0) & region).sum())
    return {'spearman': rho, 'sign_agreement': sign, 'top10_overlap': ov, 'top10_chance': ch,
            'pos_size_rel_change': abs(pa - pb) / max(pa, 1), 'pos_size_signed_change': (pb - pa) / max(pa, 1),
            'n_region': int(region.sum()), 'n_attributed': n, 'pos_reported': pa, 'pos_unclipped': pb}


def run_split(args, cli_args):
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    import torch
    from captum.attr import IntegratedGradients
    import radiomics_rs as r
    from radiomics_saliency.engines import saliency_engine as se
    from radiomics_saliency.feature_extraction import (get_mapping_method, get_texture_matrices,
                                                       prepare_radiomics_rs_attributions,
                                                       prepare_radiomics_rs_image, share_attributions)
    from radiomics_saliency.steps import saliency as saliency_step

    stash = {}
    original_set_refs = se.SaliencyMapGenerator.set_stratified_references

    def set_refs_and_stash(self, images, labels):
        chosen = original_set_refs(self, images, labels)
        stash['chosen'] = [int(c) for c in chosen]
        stash['ref_images'] = [np.asarray(images[c]) for c in chosen]
        return chosen

    se.SaliencyMapGenerator.set_stratified_references = set_refs_and_stash

    def study(images, predicted_labels, generator, cache_path, description='', **kwargs):
        if not os.path.basename(cache_path).startswith('test_'):
            return None                                   # train/dev maps are not needed
        os.makedirs(args.out, exist_ok=True)
        configs = generator.feature_configs
        gi = [i for i, (m, _) in enumerate(configs) if m == 'glszm']
        assert len(gi) == 1, gi
        gi = gi[0]
        gparams = configs[gi][1]
        n_steps = int(kwargs.get('saliency_n_steps', 32))
        assert generator.ig_reference == 'stratified' and generator.share_attributions
        assert generator.eg_samples == len(stash['ref_images']) == generator.baseline_pool.shape[0]
        device = generator.baseline_pool.device
        mt = generator.margin_target
        vec = generator.vectorizer
        off = vec.layer_offsets[gi]
        w = None   # clipped width, from the first matrix
        full_w = int(np.asarray(images[0]).shape[-1] * np.asarray(images[0]).shape[-2])

        class Clip(torch.nn.Module):
            def forward(self, z):
                n = z.shape[0]
                g = z[:, off:off + 256 * full_w].reshape(n, 256, full_w)
                g = torch.cat([g[:, :, :w - 1], g[:, :, w - 1:].sum(-1, keepdim=True)], -1).reshape(n, -1)
                return torch.cat([z[:, :off], g, z[:, off + 256 * full_w:]], 1)

        clip = Clip()

        class Extended(torch.nn.Module):
            def forward(self, z):
                return mt(clip(z))

        ig = IntegratedGradients(Extended())

        def full_glszm(image):
            m = r.glszm(prepare_radiomics_rs_image(image), omit_zeros=gparams['omit_zeros'],
                        max_size=full_w).astype('float32')
            assert m.shape == (256, full_w), m.shape
            return m

        def extended_vector(mats, full):
            parts = [torch.from_numpy(x.astype('float32')).reshape(-1) for x in mats]
            parts[gi] = torch.from_numpy(full).reshape(-1)
            return torch.cat(parts).reshape(1, -1).to(device)

        def family_maps(prepared, mats, atts):
            out = []
            for (method, params), m, a in zip(configs, mats, atts):
                a = share_attributions(method, a, m, prepared, **params)
                att = get_mapping_method(method, **params)(image=prepared,
                                                           attributions=prepare_radiomics_rs_attributions(a))
                out.append(att / (np.max(np.abs(att)) + sys.float_info.epsilon))
            return out

        # references: their full vectors must clip to the generator's pool exactly
        ref_mats = [get_texture_matrices(im, configs) for im in stash['ref_images']]
        w = ref_mats[0][gi].shape[1]
        ref_full = [extended_vector(m, full_glszm(im)) for m, im in zip(ref_mats, stash['ref_images'])]
        ref_clip_exact = all(torch.equal(clip(z), generator.baseline_pool[k:k + 1]) for k, z in enumerate(ref_full))
        assert ref_clip_exact, 'reference full vectors do not clip to the baseline pool'

        reported_all = np.load(args.reported)
        assert reported_all.shape[0] == len(images), (reported_all.shape, len(images))
        rng = np.random.default_rng(args.sample_seed + args.split)
        n = min(args.n_images, len(images))
        sample = np.sort(rng.choice(len(images), size=n, replace=False))
        targets = np.asarray(predicted_labels).reshape(-1)
        rows, checks = [], []
        started = time.perf_counter()
        for pos, idx in enumerate(sample):
            t0 = time.perf_counter()
            image = images[idx]
            prepared = prepare_radiomics_rs_image(image)
            mats = get_texture_matrices(image, configs)
            full = full_glszm(image)
            clipped_ok = np.array_equal(np.concatenate([full[:, :w - 1], full[:, w - 1:].sum(1, keepdims=True)], 1),
                                        mats[gi])
            x_orig = vec.transform(mats).to(torch.float).to(device)
            z = extended_vector(mats, full)
            c = int(targets[idx])
            generator._set_multiclass_targets(x_orig, [c])
            with torch.no_grad():
                input_exact = bool(torch.equal(clip(z), x_orig))
                logits_exact = bool(torch.equal(generator.wrapped_mlp(clip(z)), generator.wrapped_mlp(x_orig)))
                g_x = float(mt(x_orig).item())
                g_ref = float(np.mean([mt(generator.baseline_pool[k:k + 1]).item() for k in range(len(ref_full))]))
            total = torch.zeros_like(z)
            for zr in ref_full:
                total = total + ig.attribute(z, baselines=zr, target=0, n_steps=n_steps, method='gausslegendre')
            a_full = (total / float(len(ref_full))).detach()
            a_clip = clip(a_full)
            completeness_abs = abs(float(a_full.sum()) - (g_x - g_ref))

            a_full_g = a_full[0, off:off + 256 * full_w].reshape(256, full_w).cpu().numpy()
            att_clip = [a[0].cpu().numpy() for a in vec.inverse_transform(a_clip)]
            fam_rep = family_maps(prepared, mats, att_clip)
            fam_unc = list(fam_rep)
            # GLSZM family from the full attributions (true-size cells), everything else shared
            a_g = share_attributions('glszm', a_full_g, full, prepared, **gparams)
            att = get_mapping_method('glszm', **gparams)(image=prepared, attributions=prepare_radiomics_rs_attributions(a_g))
            fam_unc[gi] = att / (np.max(np.abs(att)) + sys.float_info.epsilon)
            reproduced = np.sum(np.asarray(fam_rep), axis=0).astype('float32')
            unclipped = np.sum(np.asarray(fam_unc), axis=0).astype('float32')
            reported = np.asarray(reported_all[idx], dtype='float32')

            last = np.zeros((256, w), dtype='float32')
            last[:, -1] = 1
            clipped_px = get_mapping_method('glszm', **gparams)(
                image=prepared, attributions=prepare_radiomics_rs_attributions(last)) > 0
            tissue = prepared > 0

            row = {'split': args.split, 'test_index': int(idx), 'target': c, 'n_tissue': int(tissue.sum()),
                   'n_clipped_px': int(clipped_px.sum()), 'n_clipped_zones': int(mats[gi][:, -1].sum()),
                   'max_zone_px': int(np.nonzero(full.sum(0))[0].max() + 1) if full.sum() else 0}
            for mname, (ma, mb) in (('full', (reported, unclipped)), ('glszm', (fam_rep[gi], fam_unc[gi]))):
                for rname, region in (('tissue', tissue), ('clipped', clipped_px & tissue)):
                    for k, v in region_stats(ma, mb, region).items():
                        row[f'{mname}_{rname}_{k}'] = v
            for mname, m in (('reported', reported), ('unclipped', unclipped)):
                mass = np.abs(m).sum()
                row[f'clipped_mass_share_{mname}'] = float(np.abs(m[clipped_px]).sum() / mass) if mass > 0 else float('nan')
            for mname, ma in (('reported', fam_rep[gi]), ('unclipped', fam_unc[gi])):
                mass = np.abs(ma).sum()
                row[f'glszm_clipped_mass_share_{mname}'] = float(np.abs(ma[clipped_px]).sum() / mass) if mass > 0 else float('nan')
            scale = float(np.max(np.abs(reported))) or 1.0
            row.update(check_clip_matrix_exact=bool(clipped_ok), check_input_exact=input_exact,
                       check_logits_exact=logits_exact,
                       check_repro_max_abs=float(np.max(np.abs(reproduced - reported))),
                       check_repro_max_rel=float(np.max(np.abs(reproduced - reported))) / scale,
                       check_completeness_abs=completeness_abs,
                       check_completeness_rel=completeness_abs / (abs(g_x - g_ref) + 1e-8),
                       seconds=time.perf_counter() - t0)
            # the reported map must be reproduced (2026-11-29: a copy without folds.json drew other
            # references and missed it by 0.3-0.7 of max); stop instead of comparing other maps.
            # With the right references most images reproduce to ~1e-7 but GPU run-to-run noise
            # leaves a tail up to ~1e-2 (split 1, image 312: 1.22e-2), recorded per image.
            if row['check_repro_max_rel'] > 0.1:
                raise SystemExit(f'image {idx}: reproduced map differs from the stored one by '
                                 f'{row["check_repro_max_rel"]:.2e} of its max; references {stash["chosen"]}')
            if pos < args.engine_check:
                engine = generator._attribute_batch(x_orig, [c], n_steps).detach()
                eg = engine[0, off:off + 256 * w].reshape(256, w).cpu().numpy()
                amax = float(engine.abs().max()) or 1.0
                ok = {'test_index': int(idx),
                      'max_abs_diff_all_vs_engine': float((a_clip - engine).abs().max()),
                      'max_abs_engine': amax,
                      'max_abs_diff_non_glszm': float(torch.cat([(a_clip - engine)[:, :off],
                                                                 (a_clip - engine)[:, off + 256 * w:]], 1).abs().max()),
                      'max_abs_diff_tail_sum_vs_engine_last_column':
                          float(np.max(np.abs(a_full_g[:, w - 1:].sum(1) - eg[:, -1]))),
                      'max_abs_engine_last_column': float(np.max(np.abs(eg[:, -1])))}
                checks.append(ok)
                print(f'[engine check] {ok}', flush=True)
            rows.append(row)
            print(f'[{pos + 1}/{n}] image {idx}: full/tissue spearman {row["full_tissue_spearman"]:.3f} '
                  f'top10 {row["full_tissue_top10_overlap"]:.3f}; clipped px {row["n_clipped_px"]}; '
                  f'repro {row["check_repro_max_rel"]:.1e}; {row["seconds"]:.1f}s', flush=True)

        with open(f'{args.out}/per_image.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        meta = {'split': args.split, 'reported': args.reported, 'n_test': int(len(images)), 'n_images': int(n),
                'sample_seed': int(args.sample_seed + args.split), 'sample': [int(i) for i in sample],
                'n_steps': n_steps, 'references_train_positions': stash['chosen'], 'clipped_width': int(w),
                'full_width': full_w, 'glszm_config_index': gi, 'reference_full_vectors_clip_exact': ref_clip_exact,
                'engine_checks': checks, 'seconds': time.perf_counter() - started}
        json.dump(meta, open(f'{args.out}/split.json', 'w'), indent=1)
        print(f'[done] split {args.split}: {n} images in {meta["seconds"]:.0f}s', flush=True)
        os._exit(0)

    saliency_step.generate_and_cache_saliency_maps = study
    sys.argv = ['statistical_radiomics_saliency_maps.py'] + cli_args
    runpy.run_path(os.path.join(REPO, 'statistical_radiomics_saliency_maps.py'), run_name='__main__')
    raise SystemExit('the CLI ended before reaching the test maps: was --step saliency given?')


def iqr(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {'median': None, 'q1': None, 'q3': None, 'n': 0}
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {'median': float(med), 'q1': float(q1), 'q3': float(q3), 'n': int(x.size)}


def aggregate(args):
    root = args.out
    splits = sorted(int(s) for s in os.listdir(f'{root}/splits') if os.path.exists(f'{root}/splits/{s}/split.json'))
    rows, metas = [], {}
    for s in splits:
        metas[s] = json.load(open(f'{root}/splits/{s}/split.json'))
        with open(f'{root}/splits/{s}/per_image.csv') as f:
            rows += [{k: (v == 'True' if v in ('True', 'False') else float(v)) for k, v in r.items()}
                     for r in csv.DictReader(f)]
    with open(f'{root}/per_image.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    metrics = [f'{m}_{r}_{k}' for m, r in SCOPES for k in STAT_KEYS]
    metrics += ['clipped_mass_share_reported', 'clipped_mass_share_unclipped',
                'glszm_clipped_mass_share_reported', 'glszm_clipped_mass_share_unclipped',
                'n_clipped_px', 'n_clipped_zones', 'n_tissue']
    summary = {'definition': __doc__.split('    python')[0].strip(), 'splits': splits,
               'n_images': len(rows), 'metrics': {}}
    for k in metrics:
        per_split = {s: iqr([r[k] for r in rows if int(r['split']) == s]) for s in splits}
        summary['metrics'][k] = {'over_images': iqr([r[k] for r in rows]),
                                 'over_split_medians': iqr([v['median'] for v in per_split.values()
                                                            if v['median'] is not None]),
                                 'per_split': per_split}
    summary['checks'] = {
        'clip_matrix_exact_all': all(r['check_clip_matrix_exact'] for r in rows),
        'input_exact_all': all(r['check_input_exact'] for r in rows),
        'logits_exact_all': all(r['check_logits_exact'] for r in rows),
        'reference_clip_exact_all': all(m['reference_full_vectors_clip_exact'] for m in metas.values()),
        'repro_max_rel': max(r['check_repro_max_rel'] for r in rows),
        'repro_max_abs': max(r['check_repro_max_abs'] for r in rows),
        'completeness_rel': iqr([r['check_completeness_rel'] for r in rows]),
        'engine_checks': {s: m['engine_checks'] for s, m in metas.items()},
        'images_without_clipped_zones': int(sum(r['n_clipped_px'] == 0 for r in rows)),
    }
    summary['samples'] = {s: {'sample_seed': m['sample_seed'], 'test_indices': m['sample'], 'n_test': m['n_test']}
                          for s, m in metas.items()}
    summary['seconds_per_image'] = iqr([r['seconds'] for r in rows])
    json.dump(summary, open(f'{root}/summary.json', 'w'), indent=1)
    show = ['full_tissue_spearman', 'full_tissue_top10_overlap', 'full_tissue_top10_chance', 'full_tissue_sign_agreement',
            'full_tissue_pos_size_rel_change', 'full_clipped_spearman', 'full_clipped_top10_overlap',
            'glszm_tissue_spearman', 'glszm_clipped_spearman', 'clipped_mass_share_reported',
            'clipped_mass_share_unclipped']
    for k in show:
        o = summary['metrics'][k]['over_images']
        print(f'{k}: median {o["median"]} IQR [{o["q1"]}, {o["q3"]}] n={o["n"]}')
    print('checks:', {k: v for k, v in summary['checks'].items() if k != 'engine_checks'})


def main():
    argv = sys.argv[1:]
    mode, argv = argv[0], argv[1:]
    cli_args = []
    if '--' in argv:
        cut = argv.index('--')
        argv, cli_args = argv[:cut], argv[cut + 1:]
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--reported')
    p.add_argument('--split', type=int)
    p.add_argument('--n-images', type=int, default=50)
    p.add_argument('--sample-seed', type=int, default=0)
    p.add_argument('--engine-check', type=int, default=3)
    args = p.parse_args(argv)
    if mode == 'split':
        run_split(args, cli_args)
    elif mode == 'aggregate':
        aggregate(args)
    else:
        raise SystemExit(f'unknown mode {mode}')


if __name__ == '__main__':
    main()
