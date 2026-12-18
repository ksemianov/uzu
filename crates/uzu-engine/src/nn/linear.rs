use super::weights::Shape;
use crate::{
    backends::{Backend, common::HasBackend},
    nn::{
        algebra::{OrIdentity, Product},
        weights::{
            FullPrecision, Matrix, Stack, Vectors,
            quant::{Affine, HadamardRotation, KroneckerRotation, Trellis},
        },
    },
};

/// The standard dynamic matrix quantization to do matmuls with.
///
/// It is stored as a stack with optional input and output rotations. Input rotations are per-part,
/// output rotations are global.
pub struct Linear<B: Backend>(Product<OrIdentity<HadamardRotation<B>>, Stack<LinearPart<B>>>);

enum LinearPart<B: Backend> {
    FullPrecision(Product<FullPrecision<B>, OrIdentity<HadamardRotation<B>>>),
    Affine(Product<Affine<B>, OrIdentity<HadamardRotation<B>>>),
    Trellis(Product<Trellis<B>, KroneckerRotation<B>>),
}

impl<B: Backend> HasBackend for LinearPart<B> {
    type Backend = B;
}

impl<B: Backend> Vectors for Linear<B> {
    fn shape(&self) -> Shape {
        self.0.shape()
    }
}
impl<B: Backend> Matrix for Linear<B> {}

impl<B: Backend> Vectors for LinearPart<B> {
    fn shape(&self) -> Shape {
        match self {
            LinearPart::FullPrecision(w) => w.shape(),
            LinearPart::Affine(w) => w.shape(),
            LinearPart::Trellis(w) => w.shape(),
        }
    }
}
impl<B: Backend> Matrix for LinearPart<B> {}
