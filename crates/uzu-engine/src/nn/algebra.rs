//! Nominal representations of algebraic operations on matrices, such as [sums](Add),
//! [inner products](Product), [outer products](Outer), etc.

use thiserror::Error;

use crate::{
    backends::common::HasBackend,
    nn::weights::{Matrix, MatrixDim, Shape, Vectors},
};

/// Store a sum of two matrices, `L + R`.
pub struct Add<L, R> {
    left: L,
    right: R,
}

impl<L, R> Add<L, R> {
    #[must_use]
    pub fn split(&self) -> (&L, &R) {
        (&self.left, &self.right)
    }

    #[must_use]
    pub fn left(&self) -> &L {
        &self.left
    }

    #[must_use]
    pub fn right(&self) -> &R {
        &self.right
    }
}

impl<L: Vectors, R: Vectors> Vectors for Add<L, R> {
    fn shape(&self) -> Shape {
        self.left.shape()
    }
}

impl<L: Matrix, R: Matrix> Matrix for Add<L, R> {}

/// Store the (inner) product of two matrices, `LR`.
///
/// This is mostly used for storing rotated weight matrices for better quantization. That is, we
/// might want to quantize a matrix `W`, but if we rotate by some matrix `R` then we get better use
/// of the dynamic range of the data type. So, we can store `WR` or `RW`. And, in practice, we can
/// rotate the input or the output instead of the whole matrix to do O(n) computations instead of
/// O(n^2) with the same results, since `(WR) (R^T x) = Wx` and `R^T (RW) x = Wx`.
///
/// See [`InputRotated`] and [`OutputRotated`] to better indicate intent in matmul-style ops.
pub struct Product<L, R> {
    left: L,
    right: R,
}

impl<L, R> Product<L, R> {
    pub fn new(
        left: L,
        right: R,
    ) -> Result<Self, ProductNewError>
    where
        L: Matrix,
        R: Matrix,
    {
        let dim = ProductNewError::parse(left.dim(), right.dim())?;

        Ok(Self {
            left,
            right,
        })
    }

    #[must_use]
    pub fn split(&self) -> (&L, &R) {
        (&self.left, &self.right)
    }
}

// This has to be defined on L and R as matrices because a "vectors product" is not defined per-se,
// but rather only through the matrix product.
impl<L: Matrix, R: Matrix> Vectors for Product<L, R> {
    fn shape(&self) -> Shape {
        self.dim().as_shape()
    }
}
impl<L: Matrix, R: Matrix> Matrix for Product<L, R> {
    fn dim(&self) -> MatrixDim {
        (self.left.rows(), self.right.columns()).into()
    }
}

#[derive(Debug, Clone, Copy, Error)]
#[error("Incompatible matrix dimensions (trying to multiply dims {lr}x{lc} by {rr}x{rc})")]
pub struct ProductNewError {
    lr: u32,
    lc: u32,
    rr: u32,
    rc: u32,
}

impl ProductNewError {
    // TODO: This should not be a method here
    pub fn parse(
        left: MatrixDim,
        right: MatrixDim,
    ) -> Result<MatrixDim, Self> {
        let (lr, lc) = left.into();
        let (rr, rc) = right.into();

        if lc != rr {
            return Err(Self {
                lr,
                lc,
                rr,
                rc,
            });
        }

        Ok((lr, rc).into())
    }
}

/// The outer product of two matrices.
pub struct Outer<L, R> {
    left: L,
    right: R,
}

impl<L: Matrix, R: Matrix> Vectors for Outer<L, R> {
    fn shape(&self) -> Shape {
        self.dim().as_shape()
    }
}
impl<L: Matrix, R: Matrix> Matrix for Outer<L, R> {
    fn dim(&self) -> MatrixDim {
        todo!()
    }
}

/// Either `W` or the identity matrix.
///
/// See [`OrZero`] for the additive identity.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum OrIdentity<W> {
    Id {
        shape: Shape,
    },
    NonId(W),
}

impl<W: Vectors> Vectors for OrIdentity<W> {
    fn shape(&self) -> Shape {
        match self {
            Self::Id {
                shape,
            } => *shape,
            Self::NonId(w) => w.shape(),
        }
    }
}
impl<W: Matrix> Matrix for OrIdentity<W> {}

impl<W: HasBackend> HasBackend for OrIdentity<W> {
    type Backend = W::Backend;
}

impl<W> OrIdentity<W> {
    #[must_use]
    pub fn as_non_id(&self) -> Option<&W> {
        match self {
            Self::Id {
                ..
            } => None,
            Self::NonId(w) => Some(w),
        }
    }
}

/// Either `W` or a zero matrx.
pub enum OrZero<W> {
    Zero {
        shape: Shape,
    },
    NonZero(W),
}

impl<W: Vectors> Vectors for OrZero<W> {
    fn shape(&self) -> Shape {
        match self {
            Self::Zero {
                shape,
            } => *shape,
            Self::NonZero(w) => w.shape(),
        }
    }
}
impl<W: Matrix> Matrix for OrZero<W> {}

impl<W: HasBackend> HasBackend for OrZero<W> {
    type Backend = W::Backend;
}

impl<W> OrZero<W> {
    #[must_use]
    pub fn as_nonzero(&self) -> Option<&W> {
        match self {
            Self::Zero {
                ..
            } => None,
            Self::NonZero(w) => Some(w),
        }
    }
}

// `weights` is not `W` to allow inferring a different type.
pub fn zero_like<W>(vectors: &impl Vectors) -> OrZero<W> {
    OrZero::Zero {
        shape: vectors.shape(),
    }
}

// -- Claims

pub trait AddClaim {
    fn add<T>(
        &self,
        other: T,
    ) -> Add<&Self, T> {
        Add {
            left: self,
            right: other,
        }
    }
}

impl<T: Vectors> AddClaim for T {}

/// Able to act as a linear matrix operator.
pub trait MatmulClaim {
    fn matmul<A>(
        &self,
        left: A,
    ) -> Product<A, &Self> {
        Product {
            left,
            right: self,
        }
    }
}

impl<T: Matrix> MatmulClaim for T {}
