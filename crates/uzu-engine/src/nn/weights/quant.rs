//! Schemes for storing weights with less bits while trying to preserve quality.

use crate::{
    backends::{Backend, common::HasBackend},
    data_type::QuantDataType,
    nn::{
        algebra::Product,
        weights::{Matrix, MatrixDim, Shape, Vectors},
    },
};

/// Classic quantization by rounding, with an optional [`Correction`].
pub struct Affine<B: Backend> {
    pub(super) codes: B::GlobalGpuBuffer,
    pub(super) scales: B::GlobalGpuBuffer,
    pub(super) correction: Correction<B>,
    dtype: QuantDataType,
    group_size: u32,
    pub(super) dim: MatrixDim,
}

pub enum Correction<B: Backend> {
    Symmetric,
    ZeroPoints(B::GlobalGpuBuffer),
    Biases(B::GlobalGpuBuffer),
}

pub struct Lattice<B: Backend> {
    pub(super) codes: B::GlobalGpuBuffer,
    pub(super) row_scales: B::GlobalGpuBuffer,
    pub(super) ladder_indices: B::GlobalGpuBuffer,
    pub(super) ladder: B::GlobalGpuBuffer,
    pub(super) codebook: B::GlobalGpuBuffer,
    pub(super) dim: MatrixDim,
}

pub struct Trellis<B: Backend> {
    codes: B::GlobalGpuBuffer,
    row_scales: B::GlobalGpuBuffer,
    // XXX: what?
    // codebook: TrellisCodebook,
    // format: TrellisFormat,
    pub(super) dim: MatrixDim,
}

impl<B: Backend> Vectors for Affine<B> {
    fn shape(&self) -> Shape {
        self.dim.as_shape()
    }
}

impl<B: Backend> Vectors for Lattice<B> {
    fn shape(&self) -> Shape {
        self.dim.as_shape()
    }
}

impl<B: Backend> Vectors for Trellis<B> {
    fn shape(&self) -> Shape {
        self.dim.as_shape()
    }
}

impl<B: Backend> Matrix for Affine<B> {}
impl<B: Backend> Matrix for Lattice<B> {}
impl<B: Backend> Matrix for Trellis<B> {}

// -- Rotations --

// TODO: Add doc-comment explaining Hadamard
pub struct HadamardRotation<B: Backend> {
    pub(in crate::nn) signs: B::GlobalGpuBuffer,
    block_size: u32,
    dim: u32,
}

// TODO: Add doc-comment explaining Kronecker
pub struct KroneckerRotation<B: Backend> {
    signs: B::GlobalGpuBuffer,
    orthogonal_factor: B::GlobalGpuBuffer,
    dim: u32,
}

impl<B: Backend> Vectors for HadamardRotation<B> {
    fn shape(&self) -> Shape {
        self.dim().as_shape()
    }
}
impl<B: Backend> Matrix for HadamardRotation<B> {
    fn dim(&self) -> MatrixDim {
        MatrixDim::square(self.dim)
    }
}

impl<B: Backend> HasBackend for HadamardRotation<B> {
    type Backend = B;
}

impl<B: Backend> Vectors for KroneckerRotation<B> {
    fn shape(&self) -> Shape {
        self.dim().as_shape()
    }
}
impl<B: Backend> Matrix for KroneckerRotation<B> {
    fn dim(&self) -> MatrixDim {
        MatrixDim::square(self.dim)
    }
}

impl<B: Backend> HasBackend for KroneckerRotation<B> {
    type Backend = B;
}

pub type InputRotated<W, R> = Product<W, R>;
pub type OutputRotated<W, R> = Product<R, W>;
pub type InputOutputRotated<W, R> = Product<R, Product<W, R>>;
