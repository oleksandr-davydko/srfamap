use ndarray::ArrayViewD;

/// Whether a pixel belongs to the ROI: not masked (mask == 1 excludes) and, with
/// `omit_zeros`, not background (0).
pub fn in_roi(image: &ArrayViewD<u8>, mask: &Option<ArrayViewD<u8>>, omit_zeros: bool, r: usize, c: usize) -> bool {
    !(omit_zeros && image[[r, c]] == 0) && !matches!(mask, Some(m) if m[[r, c]] == 1)
}

/// Visit every ROI pixel as a centre with the list of its ROI neighbours: all other
/// pixels within Chebyshev distance `delta` that lie inside the image and in the ROI.
/// That is PyRadiomics' neighbourhood for distances 1..=delta with the ROI as mask.
///
/// Shared by GLDM and NGTDM and by their back-projections. Pixels outside the image or
/// the ROI are not neighbours at all. (Previously the image was zero-padded and the
/// padding / background counted as neighbours, and a centre was dropped whenever ANY
/// pixel of its window was masked rather than only when the centre itself was.)
pub fn for_each_neighbourhood<F>(image: &ArrayViewD<u8>, delta: usize, omit_zeros: bool,
                                 mask: &Option<ArrayViewD<u8>>, mut visit: F)
where
    F: FnMut((usize, usize), u8, &[(usize, usize)]),
{
    let rows = image.shape()[0] as isize;
    let cols = image.shape()[1] as isize;
    let d = delta as isize;
    let mut neighbours = Vec::with_capacity(((2 * delta + 1) * (2 * delta + 1)) as usize);
    for r in 0..rows {
        for c in 0..cols {
            if !in_roi(image, mask, omit_zeros, r as usize, c as usize) {
                continue;
            }
            neighbours.clear();
            for dr in -d..=d {
                for dc in -d..=d {
                    if dr == 0 && dc == 0 {
                        continue;
                    }
                    let (nr, nc) = (r + dr, c + dc);
                    if nr < 0 || nc < 0 || nr >= rows || nc >= cols {
                        continue;
                    }
                    if in_roi(image, mask, omit_zeros, nr as usize, nc as usize) {
                        neighbours.push((nr as usize, nc as usize));
                    }
                }
            }
            visit((r as usize, c as usize), image[[r as usize, c as usize]], &neighbours);
        }
    }
}
