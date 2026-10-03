//! Texture matrices of many small regions (RFAM local features), in parallel.
//!
//! Each function takes the image already discretised (grey level 1..=Ng inside the ROI,
//! 0 outside it -- 0 doubles as the mask) and a list of boxes, inclusive (r0, r1, c0, c1)
//! bounds inside the image, and returns one dense matrix per box. A box is either a
//! sliding-window kernel around a voxel (the caller clips it to the image) or one of
//! Vuong et al.'s non-overlapping patches. Boxes run in parallel (rayon); the caller
//! turns matrices into features in torch.
//!
//! Only pixels inside the box AND in the ROI take part: a neighbour, run, zone or pair
//! never reaches outside the box.
//!
//! GLCM, GLRLM and GLSZM use the classifier's definitions (`texture_matrices`): one GLCM
//! offset per config, horizontal runs, 8-connected zones -- a box covering the image gives
//! exactly the classifier's matrix. (PyRadiomics' voxel extractor averaged GLCM and GLRLM
//! over every direction.)
//!
//! GLDM and NGTDM take a `Neighbourhood`:
//!   * `Ring`: PyRadiomics' (radiomics/src/cmatrices.c) -- neighbours at exactly Chebyshev
//!     distance `delta`; every ROI pixel is a centre, one without neighbours counting with
//!     dependence 0 / difference 0;
//!   * `Window`: the classifier's (`texture_matrices::neighbourhood`) -- neighbours within
//!     Chebyshev distance `delta`; NGTDM skips a centre without neighbours.
use ndarray::{Array2, Array3, ArrayView2};

use crate::texture_matrices::glcm::glcm_offset;
use rayon::prelude::*;

/// Inclusive (r0, r1, c0, c1).
pub type Region = (isize, isize, isize, isize);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Neighbourhood {
    Ring,
    Window,
}

/// Offsets at Chebyshev distance exactly `distance`, in PyRadiomics' `build_angles`
/// order (each dimension's offset runs from +d down to -d). Unidirectional keeps the
/// first half, which is one offset of every +/- pair.
pub fn ring_offsets(distance: usize, bidirectional: bool) -> Vec<(isize, isize)> {
    let d = distance as isize;
    let mut offsets = Vec::new();
    for dr in (-d..=d).rev() {
        for dc in (-d..=d).rev() {
            if dr.abs().max(dc.abs()) == d {
                offsets.push((dr, dc));
            }
        }
    }
    if !bidirectional {
        offsets.truncate(offsets.len() / 2);
    }
    offsets
}

/// Neighbour offsets of a GLDM/NGTDM centre (see the module docs).
pub fn neighbour_offsets(delta: usize, neighbourhood: Neighbourhood) -> Vec<(isize, isize)> {
    match neighbourhood {
        Neighbourhood::Ring => ring_offsets(delta, true),
        Neighbourhood::Window => (1..=delta).flat_map(|d| ring_offsets(d, true)).collect(),
    }
}

#[inline]
fn inside(r: isize, c: isize, b: Region) -> bool {
    r >= b.0 && r <= b.1 && c >= b.2 && c <= b.3
}

fn width(b: Region) -> usize {
    (b.3 - b.2 + 1) as usize
}

fn area(b: Region) -> usize {
    (b.1 - b.0 + 1) as usize * width(b)
}

/// Sorted grey levels of the ROI pixels inside a box.
fn region_levels(image: &ArrayView2<u16>, b: Region, seen: &mut Vec<bool>) -> Vec<u16> {
    let mut levels = Vec::new();
    for kr in b.0..=b.1 {
        for kc in b.2..=b.3 {
            let g = image[[kr as usize, kc as usize]];
            if g != 0 && !seen[g as usize] {
                seen[g as usize] = true;
                levels.push(g);
            }
        }
    }
    for &g in &levels {
        seen[g as usize] = false;
    }
    levels.sort_unstable();
    levels
}

fn max_level(image: &ArrayView2<u16>) -> usize {
    image.iter().copied().max().unwrap_or(0) as usize
}

/// Number of distinct grey levels in each box, so the caller can group boxes of similar
/// size into a chunk before building their compact GLCMs.
pub fn region_level_counts(image: ArrayView2<u16>, boxes: &[Region]) -> Vec<u32> {
    let top = max_level(&image);
    boxes.par_iter().map_init(|| vec![false; top + 1], |seen, &b| {
        region_levels(&image, b, seen).len() as u32
    }).collect()
}

/// Symmetric GLCM per box for the classifier's single offset (`angle`, `distance`; see
/// `texture_matrices::glcm::glcm_offset`) over the grey levels of that box: (V, K, K) plus
/// the levels (V, K), K being the most levels any box holds (at least 2). A box with fewer
/// levels is padded with its first level and all-zero rows/columns, which contribute
/// nothing to any feature.
///
/// Only the levels of the box are kept (a 7x7 kernel holds a few dozen of the 256): an
/// absent level is an all-zero row and column, so the features are unchanged and the
/// matrix is far smaller.
pub fn region_glcm(image: ArrayView2<u16>, boxes: &[Region], angle: u16, distance: usize)
                   -> (Array3<f32>, Array2<u16>) {
    let top = max_level(&image);
    let (dr, dc) = glcm_offset(angle, distance);
    let level_lists: Vec<Vec<u16>> = boxes.par_iter().map_init(|| vec![false; top + 1], |seen, &b| {
        region_levels(&image, b, seen)
    }).collect();
    let k = level_lists.iter().map(|l| l.len()).max().unwrap_or(0).max(2);
    let mut out = vec![0f32; boxes.len() * k * k];
    let mut level_out = vec![0u16; boxes.len() * k];
    out.par_chunks_mut(k * k)
        .zip(level_out.par_chunks_mut(k))
        .zip(boxes.par_iter().zip(level_lists.par_iter()))
        .for_each_init(|| vec![0usize; top + 1], |lut, ((m, lv), (&b, levels))| {
            for (index, &g) in levels.iter().enumerate() {
                lut[g as usize] = index;
                lv[index] = g;
            }
            let pad = levels.first().copied().unwrap_or(1);
            lv[levels.len()..].iter_mut().for_each(|v| *v = pad);
            for kr in b.0..=b.1 {
                for kc in b.2..=b.3 {
                    let g1 = image[[kr as usize, kc as usize]];
                    let (nr, nc) = (kr + dr, kc + dc);
                    if g1 == 0 || !inside(nr, nc, b) {
                        continue;
                    }
                    let g2 = image[[nr as usize, nc as usize]];
                    if g2 == 0 {
                        continue;
                    }
                    let (i, j) = (lut[g1 as usize], lut[g2 as usize]);
                    m[i * k + j] += 1.0;
                    m[j * k + i] += 1.0;
                }
            }
        });
    (
        Array3::from_shape_vec((boxes.len(), k, k), out).unwrap(),
        Array2::from_shape_vec((boxes.len(), k), level_out).unwrap(),
    )
}

/// GLRLM of horizontal runs per box, as the classifier's GLRLM: (V, Ng, widest box);
/// row = level - 1, column = run length - 1. A run is a maximal sequence of equal-level
/// ROI pixels within one row of the box; a pixel outside the ROI ends it.
pub fn region_glrlm(image: ArrayView2<u16>, boxes: &[Region], ng: usize) -> Array3<f32> {
    let nr = boxes.iter().map(|&b| width(b)).max().unwrap_or(1);
    let mut out = vec![0f32; boxes.len() * ng * nr];
    out.par_chunks_mut(ng * nr).zip(boxes.par_iter()).for_each(|(m, &b)| {
        for y in b.0..=b.1 {
            let mut gl: u16 = 0;
            let mut rl = 0usize;
            for x in b.2..=b.3 {
                let g = image[[y as usize, x as usize]];
                if g != 0 && g == gl {
                    rl += 1;
                    continue;
                }
                if gl != 0 {
                    m[(gl as usize - 1) * nr + rl] += 1.0;
                }
                gl = g;
                rl = 0;
            }
            if gl != 0 {
                m[(gl as usize - 1) * nr + rl] += 1.0;
            }
        }
    });
    Array3::from_shape_vec((boxes.len(), ng, nr), out).unwrap()
}

/// GLSZM per box: (V, Ng, columns); zones are 8-connected and confined to the box.
/// Column = zone size - 1. `max_size` > 0 clips larger zones into the last column, as the
/// classifier's GLSZM (`zone_column`) does; 0 keeps every size (PyRadiomics).
pub fn region_glszm(image: ArrayView2<u16>, boxes: &[Region], ng: usize, max_size: usize) -> Array3<f32> {
    let angles = ring_offsets(1, true);
    let largest = boxes.iter().map(|&b| area(b)).max().unwrap_or(1);
    let ns = if max_size > 0 { largest.min(max_size) } else { largest };
    let per_box = ng * ns;
    let mut out = vec![0f32; boxes.len() * per_box];
    out.par_chunks_mut(per_box).zip(boxes.par_iter()).for_each(|(m, &b)| {
        let w = width(b);
        let local = |y: isize, x: isize| (y - b.0) as usize * w + (x - b.2) as usize;
        let mut visited = vec![false; area(b)];
        let mut stack: Vec<(isize, isize)> = Vec::with_capacity(area(b));
        for sy in b.0..=b.1 {
            for sx in b.2..=b.3 {
                let gl = image[[sy as usize, sx as usize]];
                if gl == 0 || visited[local(sy, sx)] {
                    continue;
                }
                visited[local(sy, sx)] = true;
                stack.push((sy, sx));
                let mut size = 0usize;
                while let Some((y, x)) = stack.pop() {
                    size += 1;
                    for &(dy, dx) in &angles {
                        let (ny, nx) = (y + dy, x + dx);
                        if inside(ny, nx, b) && !visited[local(ny, nx)] && image[[ny as usize, nx as usize]] == gl {
                            visited[local(ny, nx)] = true;
                            stack.push((ny, nx));
                        }
                    }
                }
                m[(gl as usize - 1) * ns + size.min(ns) - 1] += 1.0;
            }
        }
    });
    Array3::from_shape_vec((boxes.len(), ng, ns), out).unwrap()
}

/// GLDM per box: (V, Ng, neighbours + 1); column = number of dependent neighbours
/// (|centre - neighbour| <= alpha). Every ROI pixel of the box is a centre.
pub fn region_gldm(image: ArrayView2<u16>, boxes: &[Region], ng: usize, alpha: u16, delta: usize,
                   neighbourhood: Neighbourhood) -> Array3<f32> {
    let angles = neighbour_offsets(delta, neighbourhood);
    let nd = angles.len() + 1;
    let per_box = ng * nd;
    let mut out = vec![0f32; boxes.len() * per_box];
    out.par_chunks_mut(per_box).zip(boxes.par_iter()).for_each(|(m, &b)| {
        for kr in b.0..=b.1 {
            for kc in b.2..=b.3 {
                let g = image[[kr as usize, kc as usize]];
                if g == 0 {
                    continue;
                }
                let mut dep = 0usize;
                for &(dr, dc) in &angles {
                    let (nr, nc) = (kr + dr, kc + dc);
                    if !inside(nr, nc, b) {
                        continue;
                    }
                    let g2 = image[[nr as usize, nc as usize]];
                    if g2 != 0 && g.abs_diff(g2) <= alpha {
                        dep += 1;
                    }
                }
                m[(g as usize - 1) * nd + dep] += 1.0;
            }
        }
    });
    Array3::from_shape_vec((boxes.len(), ng, nd), out).unwrap()
}

/// NGTDM per box: (V, Ng, 3) rows `[n_i, 0, s_i]` -- the layout of the whole-image NGTDM
/// (`[n_i, p_i, s_i]`); the feature layer recomputes p_i from n_i. A centre without ROI
/// neighbours counts with difference 0 (`Ring`, PyRadiomics) or is skipped (`Window`,
/// the classifier).
pub fn region_ngtdm(image: ArrayView2<u16>, boxes: &[Region], ng: usize, delta: usize,
                    neighbourhood: Neighbourhood) -> Array3<f32> {
    let angles = neighbour_offsets(delta, neighbourhood);
    let per_box = ng * 3;
    let mut out = vec![0f32; boxes.len() * per_box];
    out.par_chunks_mut(per_box).zip(boxes.par_iter()).for_each(|(m, &b)| {
        let mut n = vec![0f64; ng];
        let mut s = vec![0f64; ng];
        for kr in b.0..=b.1 {
            for kc in b.2..=b.3 {
                let g = image[[kr as usize, kc as usize]];
                if g == 0 {
                    continue;
                }
                let (mut count, mut sum) = (0f64, 0f64);
                for &(dr, dc) in &angles {
                    let (nr, nc) = (kr + dr, kc + dc);
                    if !inside(nr, nc, b) {
                        continue;
                    }
                    let g2 = image[[nr as usize, nc as usize]];
                    if g2 != 0 {
                        count += 1.0;
                        sum += g2 as f64;
                    }
                }
                if count == 0.0 && neighbourhood == Neighbourhood::Window {
                    continue;
                }
                let diff = if count == 0.0 { 0.0 } else { (g as f64 - sum / count).abs() };
                n[g as usize - 1] += 1.0;
                s[g as usize - 1] += diff;
            }
        }
        for level in 0..ng {
            m[level * 3] = n[level] as f32;
            m[level * 3 + 2] = s[level] as f32;
        }
    });
    Array3::from_shape_vec((boxes.len(), ng, 3), out).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_offsets_match_pyradiomics_build_angles() {
        // PyRadiomics, 2D, distances [1], mono-directional: (1,1), (1,0), (1,-1), (0,1).
        assert_eq!(ring_offsets(1, false), vec![(1, 1), (1, 0), (1, -1), (0, 1)]);
        assert_eq!(ring_offsets(1, true).len(), 8);
        assert_eq!(ring_offsets(3, false).len(), 12);
        assert_eq!(ring_offsets(3, true).len(), 24);
    }

    #[test]
    fn window_is_every_ring_up_to_delta() {
        assert_eq!(neighbour_offsets(3, Neighbourhood::Window).len(), 7 * 7 - 1);
        assert_eq!(neighbour_offsets(3, Neighbourhood::Ring).len(), 24);
    }
}
