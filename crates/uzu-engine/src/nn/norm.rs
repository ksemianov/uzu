use crate::{
    backends::{
        Backend,
        common::{HasBackend, Kernels},
    },
    nn::weights::Vectors,
};

// TODO(docs):
pub struct NormAffineWeights<K: HasBackend> {
    scales: Option<K::GlobalGpuBuffer>,
    biases: Option<K::GlobalGpuBuffer>,
    len: u32,
}

pub struct NormExec<B: Backend>(<B::Kernels as Kernels<B>>::NormalizationKernel);

pub trait RmsNormClaim {
    fn rms_norm<'b, K: HasBackend>(
        self,
        weights: &'b NormAffineWeights<K>,
    ) -> RmsNorm<Self, &'b NormAffineWeights<K>>
    where
        Self: Sized,
    {
        RmsNorm {
            vectors: self,
            weights,
        }
    }
}

pub struct RmsNorm<V, W> {
    vectors: V,
    weights: W,
}

impl<T: Vectors> RmsNormClaim for T {}
