extern crate itertools;
extern crate numpy;
extern crate pyo3;

mod explanations;
pub mod texture_matrices;
pub mod voxel_kernels;
pub mod occlusion;
mod tests;

use itertools::Itertools;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray2, PyReadonlyArrayDyn};
use numpy::ndarray::ArrayD;
use numpy::ndarray::Dimension;
use numpy::ndarray::prelude::*;
use pyo3::{pyfunction, pymodule, types::{PyAnyMethods, PyDictMethods, PyModule}, wrap_pyfunction, Bound, FromPyObject, PyResult, Python};
use pyo3::prelude::*;
use pyo3::prelude::PyModuleMethods;
use pyo3::exceptions::PyValueError;
use texture_matrices::glszm_routines::glszm as glszm_internal;
use texture_matrices::glcm::glcm as glcm_internal;
use texture_matrices::glrlm_routines::glrlm as glrlm_internal;
use texture_matrices::gldm_routines::gldm as gldm_internal;
use texture_matrices::ngtdm_routines::ngtdm as ngtdm_internal;
use explanations::glcm_saliency_map_routines::glcm_saliency_map as glcm_saliency_map_internal;
use explanations::glrlm_saliency_map_routines::glrlm_saliency_map as glrlm_saliency_map_internal;
use explanations::glszm_saliency_map::glszm_saliency_map as glszm_saliency_map_internal;
use explanations::gldm_saliency_map::gldm_saliency_map as gldm_saliency_map_internal;
use explanations::ngtdm_saliency_map::ngtdm_saliency_map as ngtdm_saliency_map_internal;

fn parse_optional_mask<'py>(
    mask: Option<&Bound<'py, PyAny>>,
    image_shape: &[usize]
) -> PyResult<Option<ArrayD<u8>>> {
    let Some(mask_any) = mask else {
        return Ok(None);
    };

    if let Ok(mask_u8) = mask_any.extract::<PyReadonlyArrayDyn<'py, u8>>() {
        let mask_view = mask_u8.as_array();
        if mask_view.shape() != image_shape {
            return Err(PyValueError::new_err(format!(
                "mask shape {:?} must match image shape {:?}",
                mask_view.shape(),
                image_shape
            )));
        }
        return Ok(Some(mask_view.to_owned().into_dyn()));
    }

    if let Ok(mask_bool) = mask_any.extract::<PyReadonlyArrayDyn<'py, bool>>() {
        let mask_view = mask_bool.as_array();
        if mask_view.shape() != image_shape {
            return Err(PyValueError::new_err(format!(
                "mask shape {:?} must match image shape {:?}",
                mask_view.shape(),
                image_shape
            )));
        }
        let converted = mask_view.mapv(|v| if v { 1u8 } else { 0u8 }).into_dyn();
        return Ok(Some(converted));
    }

    Err(PyValueError::new_err(
        "mask must be a numpy ndarray with dtype uint8 or bool"
    ))
}

#[pyfunction]
#[pyo3(signature = (image, angle, distance, omit_zeros, mask=None))]
fn glcm<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    angle: u16,
    distance: usize,
    omit_zeros: bool,
    mask: Option<&Bound<'py, PyAny>>
) -> PyResult<Bound<'py, PyArrayDyn<u32>>> {
    let x = image.as_array();
    let mask_array = parse_optional_mask(mask, x.shape())?;
    let z = glcm_internal(x, angle, distance, omit_zeros, mask_array.as_ref().map(|m| m.view())).into_dyn();
    Ok(z.into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (image, omit_zeros, mask=None))]
fn glrlm<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    omit_zeros: bool,
    mask: Option<&Bound<'py, PyAny>>
) -> PyResult<Bound<'py, PyArrayDyn<u16>>> {
    let x = image.as_array();
    let mask_array = parse_optional_mask(mask, x.shape())?;
    let z = glrlm_internal(x, omit_zeros, mask_array.as_ref().map(|m| m.view())).into_dyn();
    Ok(z.into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (image, attributions, angle, distance, omit_zeros, mask=None))]
fn glcm_saliency_map<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    attributions: PyReadonlyArrayDyn<'py, f32>,
    angle: u16,
    distance: usize,
    omit_zeros: bool,
    mask: Option<&Bound<'py, PyAny>>
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let x = image.as_array();
    let a = attributions.as_array();
    let mask_array = parse_optional_mask(mask, x.shape())?;
    let z = glcm_saliency_map_internal(x, a, angle, distance, omit_zeros, mask_array.as_ref().map(|m| m.view())).into_dyn();
    Ok(z.into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (image, attributions, omit_zeros, mask=None))]
fn glrlm_saliency_map<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    attributions: PyReadonlyArrayDyn<'py, f32>,
    omit_zeros: bool,
    mask: Option<&Bound<'py, PyAny>>
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let x = image.as_array();
    let a = attributions.as_array();
    let mask_array = parse_optional_mask(mask, x.shape())?;
    let z = glrlm_saliency_map_internal(x, a, omit_zeros, mask_array.as_ref().map(|m| m.view())).into_dyn();
    Ok(z.into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (image, attributions, omit_zeros, mask=None))]
fn glszm_saliency_map<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    attributions: PyReadonlyArrayDyn<'py, f32>,
    omit_zeros: bool,
    mask: Option<&Bound<'py, PyAny>>
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let x = image.as_array();
    let a = attributions.as_array();
    let mask_array = parse_optional_mask(mask, x.shape())?;
    let z = glszm_saliency_map_internal(x, a, omit_zeros, mask_array.as_ref().map(|m| m.view())).into_dyn();
    Ok(z.into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (image, attributions, alpha, delta, omit_zeros, mask=None))]
fn gldm_saliency_map<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    attributions: PyReadonlyArrayDyn<'py, f32>,
    alpha: u8,
    delta: usize,
    omit_zeros: bool,
    mask: Option<&Bound<'py, PyAny>>
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let x = image.as_array();
    let a = attributions.as_array();
    let mask_array = parse_optional_mask(mask, x.shape())?;
    let z = gldm_saliency_map_internal(x, a, alpha, delta, omit_zeros, mask_array.as_ref().map(|m| m.view())).into_dyn();
    Ok(z.into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (image, omit_zeros, max_size, mask=None))]
fn glszm<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    omit_zeros: bool,
    max_size: usize,
    mask: Option<&Bound<'py, PyAny>>
) -> PyResult<Bound<'py, PyArrayDyn<u16>>> {
    let x = image.as_array();
    let mask_array = parse_optional_mask(mask, x.shape())?;
    let (z, _) = glszm_internal(x, omit_zeros, max_size, mask_array.as_ref().map(|m| m.view()));
    Ok(z.into_dyn().into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (image, alpha, delta, omit_zeros, mask=None))]
fn gldm<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    alpha: u8,
    delta: usize,
    omit_zeros: bool,
    mask: Option<&Bound<'py, PyAny>>
) -> PyResult<Bound<'py, PyArrayDyn<u16>>> {
    let x = image.as_array();
    let mask_array = parse_optional_mask(mask, x.shape())?;
    let z = gldm_internal(x, alpha, delta, omit_zeros, mask_array.as_ref().map(|m| m.view()));
    Ok(z.into_dyn().into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (image, delta, omit_zeros, mask=None))]
fn ngtdm<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    delta: usize,
    omit_zeros: bool,
    mask: Option<&Bound<'py, PyAny>>
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let x = image.as_array();
    let mask_array = parse_optional_mask(mask, x.shape())?;
    let z = ngtdm_internal(x, delta, omit_zeros, mask_array.as_ref().map(|m| m.view()));
    Ok(z.into_dyn().into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (image, attributions, delta, omit_zeros, mask=None))]
fn ngtdm_saliency_map<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    attributions: PyReadonlyArrayDyn<'py, f32>,
    delta: usize,
    omit_zeros: bool,
    mask: Option<&Bound<'py, PyAny>>
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let x = image.as_array();
    let mask_array = parse_optional_mask(mask, x.shape())?;
    let z = ngtdm_saliency_map_internal(x, attributions.as_array(), delta, omit_zeros, mask_array.as_ref().map(|m| m.view()));
    Ok(z.into_dyn().into_pyarray_bound(py))
}

fn parse_regions(boxes: &PyReadonlyArray2<'_, i64>, image_shape: &[usize]) -> PyResult<Vec<voxel_kernels::Region>> {
    let view = boxes.as_array();
    if view.ncols() != 4 {
        return Err(PyValueError::new_err("boxes must have shape (V, 4): inclusive (r0, r1, c0, c1)"));
    }
    view.outer_iter().map(|row| {
        let (r0, r1, c0, c1) = (row[0], row[1], row[2], row[3]);
        if r0 < 0 || c0 < 0 || r0 > r1 || c0 > c1 || r1 as usize >= image_shape[0] || c1 as usize >= image_shape[1] {
            return Err(PyValueError::new_err(format!("box ({r0}, {r1}, {c0}, {c1}) is empty or leaves the image")));
        }
        Ok((r0 as isize, r1 as isize, c0 as isize, c1 as isize))
    }).collect()
}

fn check_levels(image: &numpy::ndarray::ArrayView2<u16>, ng: usize) -> PyResult<()> {
    if image.iter().any(|&g| g as usize > ng) {
        return Err(PyValueError::new_err(format!("image holds a grey level above ng={ng}")));
    }
    Ok(())
}

fn parse_neighbourhood(name: &str) -> PyResult<voxel_kernels::Neighbourhood> {
    match name {
        "ring" => Ok(voxel_kernels::Neighbourhood::Ring),
        "window" => Ok(voxel_kernels::Neighbourhood::Window),
        _ => Err(PyValueError::new_err(format!("neighbourhood must be 'ring' or 'window', not {name:?}"))),
    }
}

/// Texture matrices of many boxes for RFAM local features; see `voxel_kernels`. `image` is
/// the discretised image (levels 1..=Ng in the ROI, 0 outside it); `boxes` is (V, 4) of
/// inclusive (r0, r1, c0, c1).
#[pyfunction]
#[pyo3(signature = (image, boxes))]
fn region_level_counts<'py>(py: Python<'py>, image: PyReadonlyArray2<'py, u16>, boxes: PyReadonlyArray2<'py, i64>)
                            -> PyResult<Bound<'py, PyArray1<u32>>> {
    let x = image.as_array();
    let regions = parse_regions(&boxes, x.shape())?;
    let z = py.allow_threads(|| voxel_kernels::region_level_counts(x, &regions));
    Ok(z.into_pyarray_bound(py))
}

/// Compact symmetric GLCMs for one offset: returns (matrices (V, K, K), levels (V, K)).
#[pyfunction]
#[pyo3(signature = (image, boxes, angle, distance))]
fn region_glcm<'py>(py: Python<'py>, image: PyReadonlyArray2<'py, u16>, boxes: PyReadonlyArray2<'py, i64>,
                    angle: u16, distance: usize) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray2<u16>>)> {
    if ![0, 45, 90, 135].contains(&angle) || distance < 1 {
        return Err(PyValueError::new_err(format!("unsupported GLCM offset: angle {angle}, distance {distance}")));
    }
    let x = image.as_array();
    let regions = parse_regions(&boxes, x.shape())?;
    let (z, levels) = py.allow_threads(|| voxel_kernels::region_glcm(x, &regions, angle, distance));
    Ok((z.into_pyarray_bound(py), levels.into_pyarray_bound(py)))
}

#[pyfunction]
#[pyo3(signature = (image, boxes, ng))]
fn region_glrlm<'py>(py: Python<'py>, image: PyReadonlyArray2<'py, u16>, boxes: PyReadonlyArray2<'py, i64>,
                     ng: usize) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let x = image.as_array();
    let regions = parse_regions(&boxes, x.shape())?;
    check_levels(&x, ng)?;
    let z = py.allow_threads(|| voxel_kernels::region_glrlm(x, &regions, ng));
    Ok(z.into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (image, boxes, ng, max_size=0))]
fn region_glszm<'py>(py: Python<'py>, image: PyReadonlyArray2<'py, u16>, boxes: PyReadonlyArray2<'py, i64>,
                     ng: usize, max_size: usize) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let x = image.as_array();
    let regions = parse_regions(&boxes, x.shape())?;
    check_levels(&x, ng)?;
    let z = py.allow_threads(|| voxel_kernels::region_glszm(x, &regions, ng, max_size));
    Ok(z.into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (image, boxes, ng, alpha, delta, neighbourhood))]
fn region_gldm<'py>(py: Python<'py>, image: PyReadonlyArray2<'py, u16>, boxes: PyReadonlyArray2<'py, i64>,
                    ng: usize, alpha: u16, delta: usize, neighbourhood: &str) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let x = image.as_array();
    let regions = parse_regions(&boxes, x.shape())?;
    check_levels(&x, ng)?;
    let hood = parse_neighbourhood(neighbourhood)?;
    let z = py.allow_threads(|| voxel_kernels::region_gldm(x, &regions, ng, alpha, delta, hood));
    Ok(z.into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (image, boxes, ng, delta, neighbourhood))]
fn region_ngtdm<'py>(py: Python<'py>, image: PyReadonlyArray2<'py, u16>, boxes: PyReadonlyArray2<'py, i64>,
                     ng: usize, delta: usize, neighbourhood: &str) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let x = image.as_array();
    let regions = parse_regions(&boxes, x.shape())?;
    check_levels(&x, ng)?;
    let hood = parse_neighbourhood(neighbourhood)?;
    let z = py.allow_threads(|| voxel_kernels::region_ngtdm(x, &regions, ng, delta, hood));
    Ok(z.into_pyarray_bound(py))
}

fn parse_patches(boxes: &PyReadonlyArray2<'_, i64>, image_shape: &[usize]) -> PyResult<Vec<occlusion::Patch>> {
    Ok(parse_regions(boxes, image_shape)?.into_iter()
        .map(|(r0, r1, c0, c1)| occlusion::Patch { r0: r0 as usize, r1: r1 as usize, c0: c0 as usize, c1: c1 as usize })
        .collect())
}

/// Run `f` on a rayon pool of `threads` threads (0 = the global pool, RAYON_NUM_THREADS).
/// Pools are built once per thread count and kept.
fn with_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    if threads == 0 {
        return f();
    }
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let pool = POOLS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap()
        .entry(threads)
        .or_insert_with(|| Arc::new(rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()))
        .clone();
    pool.install(f)
}

fn check_2d(image: &numpy::ndarray::ArrayView2<u8>) -> PyResult<()> {
    if image.is_empty() {
        return Err(PyValueError::new_err("image is empty"));
    }
    Ok(())
}

/// Texture matrices of occluded copies of `image`, one per box of `boxes` ((K, 4),
/// inclusive (r0, r1, c0, c1)): (K, 256, 256) float32, each equal to `glcm(image,
/// mask=box)`. See `occlusion`.
#[pyfunction]
#[pyo3(signature = (image, boxes, angle, distance, omit_zeros, threads=0))]
fn occluded_glcm<'py>(py: Python<'py>, image: PyReadonlyArray2<'py, u8>, boxes: PyReadonlyArray2<'py, i64>,
                      angle: u16, distance: usize, omit_zeros: bool, threads: usize) -> PyResult<Bound<'py, PyArray3<f32>>> {
    if ![0, 45, 90, 135].contains(&angle) || distance < 1 {
        return Err(PyValueError::new_err(format!("unsupported GLCM offset: angle {angle}, distance {distance}")));
    }
    let x = image.as_array();
    check_2d(&x)?;
    let patches = parse_patches(&boxes, x.shape())?;
    let z = py.allow_threads(|| with_threads(threads, || occlusion::occluded_glcm(x, angle, distance, omit_zeros, &patches)));
    Ok(z.into_pyarray_bound(py))
}

/// As `occluded_glcm`, for `glrlm`: (K, 256, image width).
#[pyfunction]
#[pyo3(signature = (image, boxes, omit_zeros, threads=0))]
fn occluded_glrlm<'py>(py: Python<'py>, image: PyReadonlyArray2<'py, u8>, boxes: PyReadonlyArray2<'py, i64>,
                       omit_zeros: bool, threads: usize) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let x = image.as_array();
    check_2d(&x)?;
    let patches = parse_patches(&boxes, x.shape())?;
    let z = py.allow_threads(|| with_threads(threads, || occlusion::occluded_glrlm(x, omit_zeros, &patches)));
    Ok(z.into_pyarray_bound(py))
}

/// As `occluded_glcm`, for `glszm`: (K, 256, max_size); max_size must be fixed (> 0).
#[pyfunction]
#[pyo3(signature = (image, boxes, omit_zeros, max_size, threads=0))]
fn occluded_glszm<'py>(py: Python<'py>, image: PyReadonlyArray2<'py, u8>, boxes: PyReadonlyArray2<'py, i64>,
                       omit_zeros: bool, max_size: usize, threads: usize) -> PyResult<Bound<'py, PyArray3<f32>>> {
    if max_size == 0 {
        return Err(PyValueError::new_err("occluded_glszm needs max_size > 0: every copy must have the same width"));
    }
    let x = image.as_array();
    check_2d(&x)?;
    let patches = parse_patches(&boxes, x.shape())?;
    let z = py.allow_threads(|| with_threads(threads, || occlusion::occluded_glszm(x, omit_zeros, max_size, &patches)));
    Ok(z.into_pyarray_bound(py))
}

/// As `occluded_glcm`, for `gldm`: (K, 256, 256).
#[pyfunction]
#[pyo3(signature = (image, boxes, alpha, delta, omit_zeros, threads=0))]
fn occluded_gldm<'py>(py: Python<'py>, image: PyReadonlyArray2<'py, u8>, boxes: PyReadonlyArray2<'py, i64>,
                      alpha: u8, delta: usize, omit_zeros: bool, threads: usize) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let x = image.as_array();
    check_2d(&x)?;
    let patches = parse_patches(&boxes, x.shape())?;
    let z = py.allow_threads(|| with_threads(threads, || occlusion::occluded_gldm(x, alpha, delta, omit_zeros, &patches)));
    Ok(z.into_pyarray_bound(py))
}

/// As `occluded_glcm`, for `ngtdm`: (K, 256, 3).
#[pyfunction]
#[pyo3(signature = (image, boxes, delta, omit_zeros, threads=0))]
fn occluded_ngtdm<'py>(py: Python<'py>, image: PyReadonlyArray2<'py, u8>, boxes: PyReadonlyArray2<'py, i64>,
                       delta: usize, omit_zeros: bool, threads: usize) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let x = image.as_array();
    check_2d(&x)?;
    let patches = parse_patches(&boxes, x.shape())?;
    let z = py.allow_threads(|| with_threads(threads, || occlusion::occluded_ngtdm(x, delta, omit_zeros, &patches)));
    Ok(z.into_pyarray_bound(py))
}

#[pymodule]
#[pyo3(name="radiomics_rs")]
fn radiomics_rs<'py>(m: &Bound<'py, PyModule>) -> PyResult<()> {
    pyo3_log::init();
    m.add_wrapped(wrap_pyfunction!(glcm))?;
    m.add_wrapped(wrap_pyfunction!(glrlm))?;
    m.add_wrapped(wrap_pyfunction!(glszm))?;
    m.add_wrapped(wrap_pyfunction!(gldm))?;
    m.add_wrapped(wrap_pyfunction!(ngtdm))?;
    m.add_wrapped(wrap_pyfunction!(glcm_saliency_map))?;
    m.add_wrapped(wrap_pyfunction!(glrlm_saliency_map))?;
    m.add_wrapped(wrap_pyfunction!(glszm_saliency_map))?;
    m.add_wrapped(wrap_pyfunction!(gldm_saliency_map))?;
    m.add_wrapped(wrap_pyfunction!(ngtdm_saliency_map))?;
    m.add_wrapped(wrap_pyfunction!(region_level_counts))?;
    m.add_wrapped(wrap_pyfunction!(region_glcm))?;
    m.add_wrapped(wrap_pyfunction!(region_glrlm))?;
    m.add_wrapped(wrap_pyfunction!(region_glszm))?;
    m.add_wrapped(wrap_pyfunction!(region_gldm))?;
    m.add_wrapped(wrap_pyfunction!(region_ngtdm))?;
    m.add_wrapped(wrap_pyfunction!(occluded_glcm))?;
    m.add_wrapped(wrap_pyfunction!(occluded_glrlm))?;
    m.add_wrapped(wrap_pyfunction!(occluded_glszm))?;
    m.add_wrapped(wrap_pyfunction!(occluded_gldm))?;
    m.add_wrapped(wrap_pyfunction!(occluded_ngtdm))?;
    Ok(())
}
