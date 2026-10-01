use ndarray::{s, Array2, ArrayViewD};

use crate::texture_matrices::glrlm_routines::for_each_run;

/// Back-project GLRLM cell attributions: every pixel of a run receives the attribution
/// of the cell that run was counted in. Same runs as the matrix.
pub fn glrlm_saliency_map(image: ArrayViewD<u8>, attributions: ArrayViewD<f32>, omit_zeros: bool, mask: Option<ArrayViewD<u8>>) -> Array2<f32> {
    let mut map = Array2::zeros((image.shape()[0], image.shape()[1]));
    for_each_run(&image, omit_zeros, &mask, |row, start, length, value| {
        let attribution = attributions[[value as usize, length - 1]];
        let mut run = map.slice_mut(s![row, start..start + length]);
        run += attribution;
    });
    map
}
