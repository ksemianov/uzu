//! Representation of matrices and tensors. I.e., the way weights are stored.
//!
// TODO: Have a nice example diagram of like Qwen4

pub mod quant;

pub mod stack;
pub use stack::Stack;

use crate::backends::common::HasBackend;

/// A matrix with every entry spelled out in full precision.
pub struct FullPrecision<K: HasBackend> {
    data: K::GlobalGpuBuffer,
    dim: MatrixDim,
}

impl<K: HasBackend> HasBackend for FullPrecision<K> {
    type Backend = K::Backend;
}

impl<K: HasBackend> Vectors for FullPrecision<K> {
    fn shape(&self) -> Shape {
        self.dim.into()
    }
}

impl<K: HasBackend> Matrix for FullPrecision<K> {}

/// A list of vectors.
///
/// Not necessarilly a [`Matrix`], since it might lack linear operator semantics.
// TODO: Could we have a derive macro for this?
pub trait Vectors {
    fn shape(&self) -> Shape;

    fn len(&self) -> u32 {
        self.shape().len
    }

    fn width(&self) -> u32 {
        self.shape().width
    }
}

/// A linear operator in R^2.
pub trait Matrix: Vectors {
    fn dim(&self) -> MatrixDim {
        MatrixDim::from_shape(self.shape())
    }

    fn rows(&self) -> u32 {
        self.dim().rows
    }

    fn columns(&self) -> u32 {
        self.dim().columns
    }
}

impl<T: Vectors + ?Sized> Vectors for &T {
    fn shape(&self) -> Shape {
        (**self).shape()
    }
}

impl<T: Matrix + ?Sized> Matrix for &T {}

/// The shape of a [`Vectors`]. This is agnostic to orientation
/// as given by a [matrix](Matrix) in [`MatrixDim`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub len: u32,
    pub width: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatrixDim {
    rows: u32,
    columns: u32,
}

// These two are the source of truth for converting between shapes and matrix dims. All other
// conversions should be derived from these two.
impl MatrixDim {
    pub fn from_shape(shape: Shape) -> Self {
        Self {
            rows: shape.len,
            columns: shape.width,
        }
    }

    pub fn as_shape(self) -> Shape {
        Shape {
            len: self.rows,
            width: self.columns,
        }
    }

    fn square(diagonal_len: u32) -> MatrixDim {
        MatrixDim {
            rows: diagonal_len,
            columns: diagonal_len,
        }
    }
}

impl From<MatrixDim> for Shape {
    fn from(dim: MatrixDim) -> Self {
        dim.as_shape()
    }
}

// TODO: Consider removing these conversions
impl From<(u32, u32)> for MatrixDim {
    fn from((rows, columns): (u32, u32)) -> Self {
        Self {
            rows,
            columns,
        }
    }
}

impl From<MatrixDim> for (u32, u32) {
    fn from(dim: MatrixDim) -> Self {
        (dim.rows, dim.columns)
    }
}
