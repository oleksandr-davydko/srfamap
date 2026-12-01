//! Texture matrices of many occluded copies of one image, computed incrementally.
//!
//! An occluded copy is the image with one rectangular patch excluded from the texture
//! computation (mask == 1 over the patch), exactly what `texture_matrices::*` compute with
//! that mask. Instead of recomputing every copy from scratch, each copy starts from the
//! intact image's matrix and only the cells the patch can change are corrected:
//!
//!   * GLCM: pairs with at least one pixel in the patch are removed (their first pixel lies
//!     in the patch grown by the offset).
//!   * GLRLM (horizontal runs): in every row the patch covers, the runs crossing the patch
//!     columns are removed at their full length -- found by extending from the patch edges
//!     to the run ends, however long -- and the pieces left of and right of the patch are
//!     added back.
//!   * GLSZM: every zone with a pixel in the patch is removed at its full size and its
//!     remaining pixels are flood-filled again, adding each piece it falls into. A zone
//!     without a pixel in the patch keeps all its pixels and every connection between them
//!     (connectivity runs through the zone's own pixels only), so it is unchanged.
//!   * GLDM / NGTDM: only centres within Chebyshev `delta` of the patch see a different
//!     neighbourhood; their old contributions are removed and the new ones added.
//!
//! All counts are exact (integers in f32, far below 2^24), so these matrices equal the
//! full masked computation bit for bit -- except NGTDM's s_i, a sum of real-valued
//! differences, which is accumulated in f64 in a different order and can differ from the
//! full computation by f64 rounding (~1e-13 relative) before the cast to f32.
//!
//! No other mask is supported: the intact image's ROI is its non-zero pixels with
//! `omit_zeros`, else the whole image -- the occlusion maps' setting. Copies run in
//! parallel (rayon), one dense f32 matrix per patch.
use std::collections::VecDeque;

use ndarray::{Array3, ArrayView2};
use rayon::prelude::*;

use crate::texture_matrices::glcm::{glcm, glcm_offset};
use crate::texture_matrices::gldm_routines::depends;
use crate::texture_matrices::glrlm_routines::glrlm;
use crate::texture_matrices::glszm_routines::{find_zones, zone_column};

/// Inclusive pixel bounds of one occluded patch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Patch {
    pub r0: usize,
    pub r1: usize,
    pub c0: usize,
    pub c1: usize,
}

impl Patch {
    #[inline]
    pub fn contains(&self, r: usize, c: usize) -> bool {
        r >= self.r0 && r <= self.r1 && c >= self.c0 && c <= self.c1
    }

    /// The patch grown by `by` pixels on every side, clipped to a rows x cols image.
    fn grown(&self, by: usize, rows: usize, cols: usize) -> Patch {
        Patch {
            r0: self.r0.saturating_sub(by),
            r1: (self.r1 + by).min(rows - 1),
            c0: self.c0.saturating_sub(by),
            c1: (self.c1 + by).min(cols - 1),
        }
    }
}

/// One copy of `base` per patch, each corrected in place by `correct`; (K, rows, cols).
fn per_patch<F>(base: Vec<f32>, shape: (usize, usize), patches: &[Patch], correct: F) -> Array3<f32>
where
    F: Fn(&Patch, &mut [f32]) + Sync,
{
    let n = shape.0 * shape.1;
    let mut out = vec![0f32; n * patches.len()];
    out.par_chunks_mut(n.max(1)).zip(patches.par_iter()).for_each(|(m, p)| {
        m.copy_from_slice(&base);
        correct(p, m);
    });
    Array3::from_shape_vec((patches.len(), shape.0, shape.1), out).unwrap()
}

/// In the intact image's ROI (see the module docs).
#[inline]
fn in_base_roi(image: &ArrayView2<u8>, omit_zeros: bool, r: usize, c: usize) -> bool {
    !(omit_zeros && image[[r, c]] == 0)
}

pub fn occluded_glcm(image: ArrayView2<u8>, angle: u16, distance: usize, omit_zeros: bool,
                     patches: &[Patch]) -> Array3<f32> {
    let (rows, cols) = image.dim();
    let base: Vec<f32> = glcm(image.into_dyn(), angle, distance, omit_zeros, None).iter().map(|&v| v as f32).collect();
    let (dr, dc) = glcm_offset(angle, distance);
    per_patch(base, (256, 256), patches, |p, m| {
        // A pair (a, a + offset) touches the patch if a or a + offset is in it, so a lies
        // in the patch grown by the offset.
        let g = p.grown(distance, rows, cols);
        for r in g.r0..=g.r1 {
            for c in g.c0..=g.c1 {
                let (r2, c2) = (r as isize + dr, c as isize + dc);
                if r2 < 0 || c2 < 0 || r2 >= rows as isize || c2 >= cols as isize {
                    continue;
                }
                let (r2, c2) = (r2 as usize, c2 as usize);
                if !(p.contains(r, c) || p.contains(r2, c2)) {
                    continue;
                }
                if !in_base_roi(&image, omit_zeros, r, c) || !in_base_roi(&image, omit_zeros, r2, c2) {
                    continue;
                }
                let (v1, v2) = (image[[r, c]] as usize, image[[r2, c2]] as usize);
                m[v1 * 256 + v2] -= 1.0;
                m[v2 * 256 + v1] -= 1.0;
            }
        }
    })
}

/// Maximal runs of equal ROI pixels within columns lo..=hi of one row, as (length, value).
/// Correct as long as lo and hi are run boundaries (an image edge, or the pixel beyond is
/// outside the ROI or of another level).
fn segment_runs<R, V>(row: &ndarray::ArrayView1<u8>, lo: usize, hi: usize, roi: R, mut visit: V)
where
    R: Fn(usize) -> bool,
    V: FnMut(usize, u8),
{
    let mut c = lo;
    while c <= hi {
        if !roi(c) {
            c += 1;
            continue;
        }
        let value = row[c];
        let start = c;
        while c + 1 <= hi && row[c + 1] == value && roi(c + 1) {
            c += 1;
        }
        visit(c - start + 1, value);
        c += 1;
    }
}

pub fn occluded_glrlm(image: ArrayView2<u8>, omit_zeros: bool, patches: &[Patch]) -> Array3<f32> {
    let (_, cols) = image.dim();
    let base: Vec<f32> = glrlm(image.into_dyn(), omit_zeros, None).iter().map(|&v| v as f32).collect();
    per_patch(base, (256, cols), patches, |p, m| {
        for r in p.r0..=p.r1 {
            let row = image.row(r);
            let roi = |c: usize| !(omit_zeros && row[c] == 0);
            // Extend to the ends of the runs through the patch's first and last columns:
            // every run crossing the patch lies in lo..=hi, and lo, hi are run boundaries
            // both before and after the occlusion (it only removes pixels).
            let mut lo = p.c0;
            if roi(lo) {
                while lo > 0 && roi(lo - 1) && row[lo - 1] == row[lo] {
                    lo -= 1;
                }
            }
            let mut hi = p.c1;
            if roi(hi) {
                while hi + 1 < cols && roi(hi + 1) && row[hi + 1] == row[hi] {
                    hi += 1;
                }
            }
            segment_runs(&row, lo, hi, &roi, |length, value| m[value as usize * cols + length - 1] -= 1.0);
            segment_runs(&row, lo, hi, |c| roi(c) && !(c >= p.c0 && c <= p.c1),
                         |length, value| m[value as usize * cols + length - 1] += 1.0);
        }
    })
}

pub fn occluded_glszm(image: ArrayView2<u8>, omit_zeros: bool, max_size: usize, patches: &[Patch]) -> Array3<f32> {
    assert!(max_size > 0, "occluded GLSZM needs a fixed max_size: copies must share one matrix width");
    let (rows, cols) = image.dim();
    let zones = find_zones(&image.into_dyn(), omit_zeros, &None);
    let mut zone_of = vec![0u32; rows * cols];       // zone id + 1; 0 = no zone
    let mut base = vec![0f32; 256 * max_size];
    for (id, zone) in zones.iter().enumerate() {
        base[zone.value as usize * max_size + zone_column(zone.pixels.len(), max_size)] += 1.0;
        for &(r, c) in &zone.pixels {
            zone_of[r * cols + c] = id as u32 + 1;
        }
    }
    let n = 256 * max_size;
    let mut out = vec![0f32; n * patches.len()];
    out.par_chunks_mut(n).zip(patches.par_iter()).for_each_init(
        || (vec![false; rows * cols], VecDeque::new(), Vec::new()),
        |(visited, queue, hit), (m, p)| {
            m.copy_from_slice(&base);
            hit.clear();
            for r in p.r0..=p.r1 {
                for c in p.c0..=p.c1 {
                    let z = zone_of[r * cols + c];
                    if z > 0 && !hit.contains(&z) {
                        hit.push(z);
                    }
                }
            }
            for &z in hit.iter() {
                let zone = &zones[z as usize - 1];
                let level = zone.value as usize * max_size;
                m[level + zone_column(zone.pixels.len(), max_size)] -= 1.0;
                // The zone's pixels outside the patch, split into 8-connected pieces.
                for &(sr, sc) in &zone.pixels {
                    if p.contains(sr, sc) || visited[sr * cols + sc] {
                        continue;
                    }
                    visited[sr * cols + sc] = true;
                    queue.push_back((sr, sc));
                    let mut size = 0usize;
                    while let Some((y, x)) = queue.pop_front() {
                        size += 1;
                        for dy in -1isize..=1 {
                            for dx in -1isize..=1 {
                                let (ny, nx) = (y as isize + dy, x as isize + dx);
                                if (dy == 0 && dx == 0) || ny < 0 || nx < 0 || ny >= rows as isize || nx >= cols as isize {
                                    continue;
                                }
                                let (ny, nx) = (ny as usize, nx as usize);
                                let k = ny * cols + nx;
                                if zone_of[k] == z && !visited[k] && !p.contains(ny, nx) {
                                    visited[k] = true;
                                    queue.push_back((ny, nx));
                                }
                            }
                        }
                    }
                    m[level + zone_column(size, max_size)] += 1.0;
                }
                for &(r, c) in &zone.pixels {
                    visited[r * cols + c] = false;
                }
            }
        },
    );
    Array3::from_shape_vec((patches.len(), 256, max_size), out).unwrap()
}

/// Visit every centre of `region` in the ROI with its ROI neighbours' levels -- the
/// classifier's neighbourhood (`texture_matrices::neighbourhood`): all pixels within
/// Chebyshev `delta`, centre excluded, inside the image and the ROI. `roi` decides both.
fn for_each_centre<R, V>(image: &ArrayView2<u8>, delta: usize, region: Patch, roi: R, levels: &mut Vec<u8>, mut visit: V)
where
    R: Fn(usize, usize) -> bool,
    V: FnMut(u8, &[u8]),
{
    let (rows, cols) = image.dim();
    for r in region.r0..=region.r1 {
        for c in region.c0..=region.c1 {
            if !roi(r, c) {
                continue;
            }
            levels.clear();
            let w = Patch { r0: r, r1: r, c0: c, c1: c }.grown(delta, rows, cols);
            for nr in w.r0..=w.r1 {
                for nc in w.c0..=w.c1 {
                    if (nr != r || nc != c) && roi(nr, nc) {
                        levels.push(image[[nr, nc]]);
                    }
                }
            }
            visit(image[[r, c]], levels);
        }
    }
}

pub fn occluded_gldm(image: ArrayView2<u8>, alpha: u8, delta: usize, omit_zeros: bool, patches: &[Patch]) -> Array3<f32> {
    let (rows, cols) = image.dim();
    let all = Patch { r0: 0, r1: rows - 1, c0: 0, c1: cols - 1 };
    let base_roi = |r: usize, c: usize| in_base_roi(&image, omit_zeros, r, c);
    let mut base = vec![0f32; 256 * 256];
    let mut levels = Vec::new();
    let dependent = |centre: u8, levels: &[u8]| levels.iter().filter(|&&v| depends(centre, v, alpha)).count();
    for_each_centre(&image, delta, all, base_roi, &mut levels, |g, ls| base[g as usize * 256 + dependent(g, ls)] += 1.0);
    let n = 256 * 256;
    let mut out = vec![0f32; n * patches.len()];
    out.par_chunks_mut(n).zip(patches.par_iter()).for_each_init(Vec::new, |levels, (m, p)| {
        m.copy_from_slice(&base);
        let affected = p.grown(delta, rows, cols);
        for_each_centre(&image, delta, affected, base_roi, levels, |g, ls| m[g as usize * 256 + dependent(g, ls)] -= 1.0);
        let occluded_roi = |r: usize, c: usize| base_roi(r, c) && !p.contains(r, c);
        for_each_centre(&image, delta, affected, occluded_roi, levels, |g, ls| m[g as usize * 256 + dependent(g, ls)] += 1.0);
    });
    Array3::from_shape_vec((patches.len(), 256, 256), out).unwrap()
}

/// |centre - neighbourhood mean|, the same expression as `ngtdm_routines::ngtdm`.
#[inline]
fn ngtdm_difference(centre: u8, levels: &[u8]) -> f64 {
    let mean = levels.iter().map(|&v| v as f64).sum::<f64>() / levels.len() as f64;
    (centre as f64 - mean).abs()
}

pub fn occluded_ngtdm(image: ArrayView2<u8>, delta: usize, omit_zeros: bool, patches: &[Patch]) -> Array3<f32> {
    let (rows, cols) = image.dim();
    let all = Patch { r0: 0, r1: rows - 1, c0: 0, c1: cols - 1 };
    let base_roi = |r: usize, c: usize| in_base_roi(&image, omit_zeros, r, c);
    let mut counts = vec![0f64; 256];
    let mut s = vec![0f64; 256];
    let mut levels = Vec::new();
    for_each_centre(&image, delta, all, base_roi, &mut levels, |g, ls| {
        if !ls.is_empty() {                     // a centre without neighbours is skipped
            counts[g as usize] += 1.0;
            s[g as usize] += ngtdm_difference(g, ls);
        }
    });
    let mut out = vec![0f32; 256 * 3 * patches.len()];
    out.par_chunks_mut(256 * 3).zip(patches.par_iter()).for_each_init(
        || (Vec::new(), vec![0f64; 256], vec![0f64; 256]),
        |(levels, n, si), (m, p)| {
            n.copy_from_slice(&counts);
            si.copy_from_slice(&s);
            let affected = p.grown(delta, rows, cols);
            for_each_centre(&image, delta, affected, base_roi, levels, |g, ls| {
                if !ls.is_empty() {
                    n[g as usize] -= 1.0;
                    si[g as usize] -= ngtdm_difference(g, ls);
                }
            });
            let occluded_roi = |r: usize, c: usize| base_roi(r, c) && !p.contains(r, c);
            for_each_centre(&image, delta, affected, occluded_roi, levels, |g, ls| {
                if !ls.is_empty() {
                    n[g as usize] += 1.0;
                    si[g as usize] += ngtdm_difference(g, ls);
                }
            });
            let total: f64 = n.iter().sum();
            for g in 0..256 {
                m[g * 3] = n[g] as f32;
                m[g * 3 + 1] = if total > 0.0 { (n[g] / total) as f32 } else { 0.0 };
                // A level whose centres all went keeps a rounding residue: set it to 0.
                m[g * 3 + 2] = if n[g] > 0.0 { si[g] as f32 } else { 0.0 };
            }
        },
    );
    Array3::from_shape_vec((patches.len(), 256, 3), out).unwrap()
}
