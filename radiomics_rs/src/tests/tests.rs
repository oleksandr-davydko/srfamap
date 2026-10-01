// Small hand-checkable cases for the texture matrices and their back-projections.
// Agreement with PyRadiomics on realistic images is tested from Python
// (tests/test_texture_matrices_vs_pyradiomics.py); these pin down the semantics.
use ndarray::{Array2, ArrayD};

use crate::explanations::gldm_saliency_map::gldm_saliency_map;
use crate::explanations::glcm_saliency_map_routines::glcm_saliency_map;
use crate::explanations::glrlm_saliency_map_routines::glrlm_saliency_map;
use crate::explanations::glszm_saliency_map::glszm_saliency_map;
use crate::explanations::ngtdm_saliency_map::ngtdm_saliency_map;
use crate::texture_matrices::glcm::glcm;
use crate::texture_matrices::gldm_routines::gldm;
use crate::texture_matrices::glrlm_routines::glrlm;
use crate::texture_matrices::glszm_routines::glszm;
use crate::texture_matrices::ngtdm_routines::ngtdm;

/// `img![[1, 2], [3, 4]]` -> a 2x2 u8 image.
macro_rules! img {
    ($([$($x:expr),*]),* $(,)?) => {{
        let rows: Vec<Vec<u8>> = vec![$(vec![$($x),*]),*];
        let (r, c) = (rows.len(), rows[0].len());
        Array2::from_shape_vec((r, c), rows.concat()).unwrap().into_dyn()
    }};
}

fn distinct_3x3() -> ArrayD<u8> {
    img![[1, 2, 3], [4, 5, 6], [7, 8, 9]]
}

#[test]
fn test_glcm_counts_every_valid_pair_in_both_directions() {
    // 0 degrees: 3 rows x 2 pairs, including the last row (previously dropped); each
    // pair counted as (i, j) and (j, i).
    let m = glcm(distinct_3x3().view(), 0, 1, false, None);
    assert_eq!(m.sum(), 12);
    assert_eq!((m[[7, 8]], m[[8, 7]]), (1, 1));
    // 90 degrees: 2 x 3 pairs, including the last column (previously dropped).
    let m = glcm(distinct_3x3().view(), 90, 1, false, None);
    assert_eq!(m.sum(), 12);
    assert_eq!((m[[3, 6]], m[[6, 3]]), (1, 1));
    // 135 degrees, (r, c) -> (r+1, c-1): (2,4), (3,5), (5,7), (6,8).
    let m = glcm(distinct_3x3().view(), 135, 1, false, None);
    assert_eq!(m.sum(), 8);
    assert_eq!(m[[2, 4]] + m[[3, 5]] + m[[5, 7]] + m[[6, 8]], 4);
    assert_eq!(m, m.t());
}

#[test]
fn test_glcm_rare_pair_does_not_form_an_isolated_block() {
    // The asymmetric matrix made "3 above" and "3 below" separate graph nodes, so a pair
    // like (3 above 7) could be an isolated block. Symmetric counting links 3 and 7 both
    // ways, and the same pair appears on both sides of the diagonal.
    let image = img![[3], [7], [7]];
    let m = glcm(image.view(), 90, 1, false, None);
    assert_eq!((m[[3, 7]], m[[7, 3]], m[[7, 7]]), (1, 1, 2));
}

#[test]
fn test_glcm_omit_zeros_drops_pairs_touching_background() {
    let image = img![[1, 0, 2]];
    assert_eq!(glcm(image.view(), 0, 1, true, None).sum(), 0);
    assert_eq!(glcm(image.view(), 0, 1, false, None).sum(), 4);
}

#[test]
fn test_glcm_masked_excludes_pairs() {
    let image = img![[1, 2], [3, 4]];
    let mask = img![[0, 1], [0, 0]];
    assert_eq!(glcm(image.view(), 0, 1, false, None)[[1, 2]], 1);
    assert_eq!(glcm(image.view(), 0, 1, false, Some(mask.view()))[[1, 2]], 0);
    assert_eq!(glcm(image.view(), 0, 1, false, Some(mask.view()))[[2, 1]], 0);
}

#[test]
fn test_glcm_saliency_map_credits_both_pixels_with_both_cells() {
    // Pair (1, 2) is counted in cells (1, 2) and (2, 1); both pixels get the sum.
    let image = img![[1, 2, 3]];
    let mut a = Array2::<f32>::zeros((256, 256));
    a[[1, 2]] = 10.0;
    a[[2, 1]] = 4.0;
    a[[2, 3]] = 1.0;
    let map = glcm_saliency_map(image.view(), a.into_dyn().view(), 0, 1, false, None);
    assert_eq!(map, Array2::from(vec![[14.0f32, 15.0, 1.0]]));
}

#[test]
fn test_glrlm_mask_splits_runs() {
    // The masked pixel ends the run: two runs of length 1 instead of one of length 3.
    let image = img![[2, 2, 2, 1]];
    let mask = img![[0, 1, 0, 0]];
    let m = glrlm(image.view(), false, Some(mask.view()));
    assert_eq!(m[[2, 0]], 2);
    assert_eq!(m[[2, 2]], 0);
    assert_eq!(m[[1, 0]], 1);
    assert_eq!(glrlm(image.view(), false, None)[[2, 2]], 1);
}

#[test]
fn test_glrlm_saliency_map_credits_full_run() {
    let image = img![[2, 2, 1]];
    let mut a = Array2::<f32>::zeros((256, 4));
    a[[2, 1]] = 10.0; // run of two 2's: length 2 -> column 1
    a[[1, 0]] = 5.0;
    let map = glrlm_saliency_map(image.view(), a.into_dyn().view(), true, None);
    assert_eq!(map, Array2::from(vec![[10.0f32, 10.0, 5.0]]));
}

#[test]
fn test_glrlm_omit_zeros_excludes_background_singletons() {
    let image = img![[3, 0, 3]];
    let m = glrlm(image.view(), true, None);
    assert_eq!(m[[0, 0]], 0);
    assert_eq!(m[[3, 0]], 2);
    let mut a = Array2::<f32>::zeros((256, 4));
    a[[3, 0]] = 7.0;
    a[[0, 0]] = 99.0; // must never be applied
    let map = glrlm_saliency_map(image.view(), a.into_dyn().view(), true, None);
    assert_eq!(map, Array2::from(vec![[7.0f32, 0.0, 7.0]]));
}

#[test]
fn test_glszm_column_is_zone_size_minus_one() {
    let image = img![[5, 5], [5, 1]];
    let (m, _) = glszm(image.view(), false, 8, None);
    assert_eq!(m[[5, 2]], 1); // zone of three 5's
    assert_eq!(m[[1, 0]], 1); // single 1
    assert_eq!(m.sum(), 2);
}

#[test]
fn test_glszm_mask_removes_pixels_from_zones() {
    let image = img![[5, 5, 1], [5, 5, 1], [2, 2, 2]];
    let mask = img![[0, 0, 0], [0, 1, 0], [0, 0, 0]];
    let (unmasked, _) = glszm(image.view(), false, 10, None);
    let (masked, _) = glszm(image.view(), false, 10, Some(mask.view()));
    assert_eq!(unmasked[[5, 3]], 1); // four 5's
    assert_eq!(masked[[5, 3]], 0);
    assert_eq!(masked[[5, 2]], 1);   // the masked pixel left the zone, which still counts
    assert_eq!(masked[[1, 1]], 1);
    assert_eq!(masked[[2, 2]], 1);
}

#[test]
fn test_glszm_clips_oversized_zones_into_last_column() {
    let image = ArrayD::<u8>::from_elem(vec![16, 16], 7);
    let (m, _) = glszm(image.view(), true, 4, None);
    assert_eq!(m[[7, 3]], 1);
    assert_eq!(m.sum(), 1);
    let a = Array2::<f32>::ones((256, 4)).into_dyn();
    assert!(glszm_saliency_map(image.view(), a.view(), true, None).iter().all(|&v| v == 1.0));
}

#[test]
fn test_gldm_counts_in_image_neighbours_but_not_the_centre() {
    // All equal, alpha 0, delta 1: corners have 3 neighbours, edges 5, the centre 8.
    let image = ArrayD::<u8>::from_elem(vec![3, 3], 5);
    let m = gldm(image.view(), 0, 1, false, None);
    assert_eq!(m[[5, 3]], 4);
    assert_eq!(m[[5, 5]], 4);
    assert_eq!(m[[5, 8]], 1);
}

#[test]
fn test_gldm_saliency_map_credits_only_dependent_pixels() {
    // Distinct values, alpha 0: the centre has no dependent neighbour (column 0), so its
    // attribution goes to the centre alone, not to the 8 window pixels.
    let mut a = Array2::<f32>::zeros((256, 16));
    a[[5, 0]] = 100.0;
    let map = gldm_saliency_map(distinct_3x3().view(), a.into_dyn().view(), 0, 1, false, None);
    let mut expected = Array2::<f32>::zeros((3, 3));
    expected[[1, 1]] = 100.0;
    assert_eq!(map, expected);
}

#[test]
fn test_ngtdm_has_no_u8_overflow() {
    // Bright pixels overflowed the old u8 window sum. Centre 100 among eight 200's:
    // s_100 = |100 - 200| = 100; a corner 200 sees (200, 200, 100), mean 166.67.
    let image = img![[200, 200, 200], [200, 100, 200], [200, 200, 200]];
    let m = ngtdm(image.view(), 1, true, None);
    assert_eq!(m[[100, 0]], 1.0);
    assert!((m[[100, 2]] - 100.0).abs() < 1e-4);
    assert_eq!(m[[200, 0]], 8.0);
    let corner = 200.0 - (200.0 + 200.0 + 100.0) / 3.0;
    let edge = 200.0 - (200.0 * 4.0 + 100.0) / 5.0;
    assert!((m[[200, 2]] - (4.0 * corner + 4.0 * edge) as f32).abs() < 1e-3);
    assert!((m.column(1).sum() - 1.0).abs() < 1e-6);
}

#[test]
fn test_ngtdm_saliency_map_credits_centre_and_neighbours() {
    let image = img![[1, 2]];
    let mut a = Array2::<f32>::zeros((256, 3));
    a[[1, 0]] = 1.0;
    a[[1, 1]] = 2.0;
    a[[1, 2]] = 10.0;
    let map = ngtdm_saliency_map(image.view(), a.into_dyn().view(), 1, true, None);
    // Centre (value 1) gets 1 + 2 + 10; its neighbour gets the s_i term, 10.
    assert_eq!(map, Array2::from(vec![[13.0f32, 10.0]]));
}
