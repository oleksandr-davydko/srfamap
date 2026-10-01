use ndarray::{Array2, ArrayViewD};

use crate::texture_matrices::glszm_routines::{find_zones, zone_column};

/// Back-project GLSZM cell attributions: every pixel of a zone receives the attribution
/// of the cell that zone was counted in. Zones and columns come from the same functions
/// as the matrix (including the clipping of oversized zones into the last column).
pub fn glszm_saliency_map(image: ArrayViewD<u8>, attributions: ArrayViewD<f32>, omit_zeros: bool, mask: Option<ArrayViewD<u8>>) -> Array2<f32> {
    let max_size = attributions.shape()[1];
    let mut map = Array2::zeros((image.shape()[0], image.shape()[1]));
    for zone in find_zones(&image, omit_zeros, &mask) {
        let attribution = attributions[[zone.value as usize, zone_column(zone.pixels.len(), max_size)]];
        for (r, c) in zone.pixels {
            map[[r, c]] = attribution;
        }
    }
    map
}
