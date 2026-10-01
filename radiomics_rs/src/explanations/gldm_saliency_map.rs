use ndarray::{Array2, ArrayViewD};

use crate::texture_matrices::gldm_routines::depends;
use crate::texture_matrices::neighbourhood::for_each_neighbourhood;

/// Back-project GLDM cell attributions: the centre and its dependent neighbours -- the
/// pixels that formed that entry -- receive the attribution of the cell the centre was
/// counted in. Same neighbourhoods and the same column as the matrix.
pub fn gldm_saliency_map(image: ArrayViewD<u8>, attributions: ArrayViewD<f32>,
                         alpha: u8, delta: usize, omit_zeros: bool, mask: Option<ArrayViewD<u8>>) -> Array2<f32> {
    let mut map = Array2::zeros((image.shape()[0], image.shape()[1]));
    for_each_neighbourhood(&image, delta, omit_zeros, &mask, |centre, value, neighbours| {
        let dependent: Vec<(usize, usize)> = neighbours.iter().copied()
            .filter(|&(r, c)| depends(value, image[[r, c]], alpha)).collect();
        let attribution = attributions[[value as usize, dependent.len()]];
        map[[centre.0, centre.1]] += attribution;
        for (r, c) in dependent {
            map[[r, c]] += attribution;
        }
    });
    map
}
