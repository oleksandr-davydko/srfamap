use ndarray::{Array2, ArrayViewD};

use crate::texture_matrices::glcm::for_each_glcm_pair;

/// Back-project GLCM cell attributions onto the image: both pixels of every pair the
/// matrix counted receive that pair's cell attribution. The pairs come from the same
/// enumerator as the matrix, so every counted pair is credited and nothing else is.
pub fn glcm_saliency_map(image: ArrayViewD<u8>, attributions: ArrayViewD<f32>, angle: u16, distance: usize, omit_zeros: bool, mask: Option<ArrayViewD<u8>>) -> Array2<f32> {
    let mut map = Array2::zeros((image.shape()[0], image.shape()[1]));
    for_each_glcm_pair(&image, angle, distance, omit_zeros, &mask, |first, second, v1, v2| {
        let attribution = attributions[[v1 as usize, v2 as usize]];
        map[[first.0, first.1]] += attribution;
        map[[second.0, second.1]] += attribution;
    });
    map
}
