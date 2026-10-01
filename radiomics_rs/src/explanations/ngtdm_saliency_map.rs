use ndarray::{Array2, ArrayViewD};

use crate::texture_matrices::neighbourhood::for_each_neighbourhood;

/// Back-project NGTDM attributions: the centre receives its row's n_i and p_i
/// attributions, and the centre plus the neighbours its s_i term averaged over receive
/// the s_i attribution. Same neighbourhoods as the matrix, and centres the matrix
/// skipped (no ROI neighbour) are skipped here too.
pub fn ngtdm_saliency_map(image: ArrayViewD<u8>, attributions: ArrayViewD<f32>, delta: usize, omit_zeros: bool, mask: Option<ArrayViewD<u8>>) -> Array2<f32> {
    let mut map = Array2::zeros((image.shape()[0], image.shape()[1]));
    for_each_neighbourhood(&image, delta, omit_zeros, &mask, |centre, value, neighbours| {
        if neighbours.is_empty() {
            return;
        }
        let row = value as usize;
        map[[centre.0, centre.1]] += attributions[[row, 0]] + attributions[[row, 1]] + attributions[[row, 2]];
        for &(r, c) in neighbours {
            map[[r, c]] += attributions[[row, 2]];
        }
    });
    map
}
