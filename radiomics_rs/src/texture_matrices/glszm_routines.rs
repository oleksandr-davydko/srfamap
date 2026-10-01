use std::collections::VecDeque;

use ndarray::{Array2, ArrayViewD};

/// One 8-connected zone of equal grey level.
pub struct Zone {
    pub value: u8,
    pub pixels: Vec<(usize, usize)>,
}

/// All 8-connected zones of equal grey level (PyRadiomics' 2D connectivity).
///
/// Shared by the matrix and its back-projection. A pixel takes part in a zone only if
/// it is not masked (mask == 1) and, with `omit_zeros`, not 0, so a zone can never grow
/// across masked or background pixels. (Previously masked pixels joined zones and any
/// zone touching the mask was then dropped as a whole.) Each pixel is enqueued once.
pub fn find_zones(image: &ArrayViewD<u8>, omit_zeros: bool, mask: &Option<ArrayViewD<u8>>) -> Vec<Zone> {
    let rows = image.shape()[0];
    let cols = image.shape()[1];
    let eligible = |r: usize, c: usize| -> bool {
        !(omit_zeros && image[[r, c]] == 0) && !matches!(mask, Some(m) if m[[r, c]] == 1)
    };
    let mut visited = Array2::<bool>::from_elem((rows, cols), false);
    let mut zones = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            if visited[[r, c]] || !eligible(r, c) {
                continue;
            }
            let value = image[[r, c]];
            let mut pixels = Vec::new();
            let mut queue = VecDeque::new();
            visited[[r, c]] = true;
            queue.push_back((r, c));
            while let Some((y, x)) = queue.pop_front() {
                pixels.push((y, x));
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dy == 0 && dx == 0 {
                            continue;
                        }
                        let (ny, nx) = (y as isize + dy, x as isize + dx);
                        if ny < 0 || nx < 0 || ny >= rows as isize || nx >= cols as isize {
                            continue;
                        }
                        let (ny, nx) = (ny as usize, nx as usize);
                        if !visited[[ny, nx]] && image[[ny, nx]] == value && eligible(ny, nx) {
                            visited[[ny, nx]] = true;
                            queue.push_back((ny, nx));
                        }
                    }
                }
            }
            zones.push(Zone { value, pixels });
        }
    }
    zones
}

/// Matrix column of a zone of `size` pixels: size s is stored at s - 1, the same
/// 1-based convention as GLRLM run lengths and PyRadiomics. (It was stored at s, so
/// every zone read one pixel larger in the features.) Zones larger than the matrix is
/// wide are clipped into its last column rather than dropped, so they still count.
pub fn zone_column(size: usize, max_size: usize) -> usize {
    size.min(max_size) - 1
}

/// GLSZM and the zone-id map (0 = no zone). `fixed_max_size` 0 sizes the matrix to the
/// largest zone.
pub fn glszm(image: ArrayViewD<u8>, omit_zeros: bool, fixed_max_size: usize, mask: Option<ArrayViewD<u8>>) -> (Array2<u16>, Array2<u32>) {
    let zones = find_zones(&image, omit_zeros, &mask);
    let max_size = match fixed_max_size {
        0 => zones.iter().map(|z| z.pixels.len()).max().unwrap_or(1),
        _ => fixed_max_size,
    };
    let mut glszm = Array2::zeros((256, max_size));
    let mut zone_map = Array2::zeros((image.shape()[0], image.shape()[1]));
    for (id, zone) in zones.iter().enumerate() {
        glszm[[zone.value as usize, zone_column(zone.pixels.len(), max_size)]] += 1;
        for &(r, c) in &zone.pixels {
            zone_map[[r, c]] = id as u32 + 1;
        }
    }
    (glszm, zone_map)
}
