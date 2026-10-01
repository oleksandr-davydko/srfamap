use ndarray::{Array2, ArrayViewD};

use crate::texture_matrices::neighbourhood::for_each_neighbourhood;

/// Whether a neighbour depends on the centre: |centre - neighbour| <= alpha.
pub fn depends(centre: u8, neighbour: u8, alpha: u8) -> bool {
    (centre as i16 - neighbour as i16).abs() <= alpha as i16
}

/// GLDM: row = centre grey level, column = number of dependent neighbours (0-based, as
/// PyRadiomics stores it). The centre itself is not counted. (It used to be -- it always
/// "depends" on itself -- so every entry sat one column to the right.)
pub fn gldm(image: ArrayViewD<u8>, alpha: u8, delta: usize, omit_zeros: bool, mask: Option<ArrayViewD<u8>>) -> Array2<u16> {
    let mut gldm = Array2::zeros((256, 256));
    for_each_neighbourhood(&image, delta, omit_zeros, &mask, |_, centre, neighbours| {
        let dependent = neighbours.iter().filter(|&&(r, c)| depends(centre, image[[r, c]], alpha)).count();
        gldm[[centre as usize, dependent]] += 1;
    });
    gldm
}
