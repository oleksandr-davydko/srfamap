use ndarray::{Array2, ArrayViewD};

/// Row/column offset of the second pixel of a co-occurring pair.
pub fn glcm_offset(angle: u16, distance: usize) -> (isize, isize) {
    let d = distance as isize;
    match angle {
        0 => (0, d),
        45 => (d, d),
        90 => (d, 0),
        135 => (d, -d),
        _ => panic!("specified angle is not supported"),
    }
}

/// Visit every co-occurring pixel pair the GLCM counts, as (first, second, values).
///
/// Shared by the matrix and its saliency back-projection, so the two can never disagree
/// about which pairs exist. Every pixel is a candidate first pixel; a pair is skipped
/// only if its second pixel falls outside the image. (The previous loop ran over
/// `0..rows-d` x `0..cols-d` for every angle, dropping whole valid rows/columns, and at
/// 135 degrees `j - d` wrapped for the first `d` columns; the bounds check also compared
/// rows against the width.)
///
/// A pair is excluded if either pixel is masked (mask == 1) or, with `omit_zeros`, if
/// either pixel is 0 -- the background is outside the ROI, as with a PyRadiomics mask.
/// (Previously only pairs with BOTH pixels 0 were dropped, so tissue/background pairs
/// still entered the matrix.)
pub fn for_each_glcm_pair<F>(image: &ArrayViewD<u8>, angle: u16, distance: usize, omit_zeros: bool,
                             mask: &Option<ArrayViewD<u8>>, mut visit: F)
where
    F: FnMut((usize, usize), (usize, usize), u8, u8),
{
    if distance < 1 {
        panic!("distance cannot be smaller than 1");
    }
    let (dr, dc) = glcm_offset(angle, distance);
    let rows = image.shape()[0] as isize;
    let cols = image.shape()[1] as isize;
    for r in 0..rows {
        for c in 0..cols {
            let (r2, c2) = (r + dr, c + dc);
            if r2 < 0 || r2 >= rows || c2 < 0 || c2 >= cols {
                continue;
            }
            let first = (r as usize, c as usize);
            let second = (r2 as usize, c2 as usize);
            let v1 = image[[first.0, first.1]];
            let v2 = image[[second.0, second.1]];
            if omit_zeros && (v1 == 0 || v2 == 0) {
                continue;
            }
            if let Some(m) = mask {
                if m[[first.0, first.1]] == 1 || m[[second.0, second.1]] == 1 {
                    continue;
                }
            }
            visit(first, second, v1, v2);
        }
    }
}

/// Symmetric GLCM (PyRadiomics' default, `symmetricalGLCM=True`): every pair counts as
/// both (v1, v2) and (v2, v1), i.e. P + P^T of the one-directional matrix, so the order
/// of the two pixels does not matter.
///
/// The one-directional matrix it replaced (FEATURE_VERSION < 3) treats "level i as first
/// pixel" and "level i as second pixel" as different nodes of the co-occurrence graph,
/// so a single rare pair forms an isolated block. That made the matrix disconnected in
/// 45-100% of images (every unmasked liver frame at 90 degrees, via the scanner overlay),
/// pinning MCC to exactly 1 and leaving it a numerically constant feature whose
/// standardisation then amplified rounding noise by ~1e5 along attribution paths.
pub fn glcm(image: ArrayViewD<u8>, angle: u16, distance: usize, omit_zeros: bool, mask: Option<ArrayViewD<u8>>) -> Array2<u32> {
    let mut glcm = Array2::zeros((256, 256));
    for_each_glcm_pair(&image, angle, distance, omit_zeros, &mask, |_, _, v1, v2| {
        glcm[[v1 as usize, v2 as usize]] += 1;
        glcm[[v2 as usize, v1 as usize]] += 1;
    });
    glcm
}
