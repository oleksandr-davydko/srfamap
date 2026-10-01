use ndarray::{Array2, ArrayViewD};

use crate::texture_matrices::neighbourhood::for_each_neighbourhood;

/// NGTDM rows `[n_i, p_i, s_i]` per grey level i.
///
/// A centre with no ROI neighbour is skipped, as in PyRadiomics. The neighbourhood mean
/// is accumulated in f64: it used to be a sum over the window's u8 pixels in u8
/// arithmetic, which wraps silently in a release build, so s_i was garbage for almost
/// every pixel (4-19x PyRadiomics' value on test images). p_i is n_i over the voxels
/// actually counted rather than over the whole image.
pub fn ngtdm(image: ArrayViewD<u8>, delta: usize, omit_zeros: bool, mask: Option<ArrayViewD<u8>>) -> Array2<f32> {
    let mut counts = vec![0f64; 256];
    let mut s = vec![0f64; 256];
    for_each_neighbourhood(&image, delta, omit_zeros, &mask, |_, centre, neighbours| {
        if neighbours.is_empty() {
            return;
        }
        let mean = neighbours.iter().map(|&(r, c)| image[[r, c]] as f64).sum::<f64>() / neighbours.len() as f64;
        counts[centre as usize] += 1.0;
        s[centre as usize] += (centre as f64 - mean).abs();
    });
    let total: f64 = counts.iter().sum();
    let mut ngtdm = Array2::zeros((256, 3));
    for g in 0..256 {
        ngtdm[[g, 0]] = counts[g] as f32;
        ngtdm[[g, 1]] = if total > 0.0 { (counts[g] / total) as f32 } else { 0.0 };
        ngtdm[[g, 2]] = s[g] as f32;
    }
    ngtdm
}
