use ndarray::{Array2, ArrayViewD};

use crate::texture_matrices::neighbourhood::in_roi;

/// Visit every horizontal run as (row, first column, length, value): a maximal sequence
/// of consecutive ROI pixels of equal grey level.
///
/// Shared by the matrix and its back-projection. A pixel outside the ROI (masked, or 0
/// with `omit_zeros`) ends the run it interrupts, so the pixels on either side form
/// separate runs, as in PyRadiomics. (A run containing a masked pixel used to be dropped
/// as a whole.)
pub fn for_each_run<F>(image: &ArrayViewD<u8>, omit_zeros: bool, mask: &Option<ArrayViewD<u8>>, mut visit: F)
where
    F: FnMut(usize, usize, usize, u8),
{
    let rows = image.shape()[0];
    let cols = image.shape()[1];
    for r in 0..rows {
        let mut c = 0;
        while c < cols {
            if !in_roi(image, mask, omit_zeros, r, c) {
                c += 1;
                continue;
            }
            let value = image[[r, c]];
            let start = c;
            while c + 1 < cols && image[[r, c + 1]] == value && in_roi(image, mask, omit_zeros, r, c + 1) {
                c += 1;
            }
            visit(r, start, c - start + 1, value);
            c += 1;
        }
    }
}

/// GLRLM of horizontal runs: row = grey level, column = run length - 1.
pub fn glrlm(image: ArrayViewD<u8>, omit_zeros: bool, mask: Option<ArrayViewD<u8>>) -> Array2<u16> {
    let mut matrix = Array2::zeros((256, image.shape()[1]));
    for_each_run(&image, omit_zeros, &mask, |_, _, length, value| {
        matrix[[value as usize, length - 1]] += 1;
    });
    matrix
}
