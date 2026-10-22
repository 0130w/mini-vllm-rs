use mini_vllm::constants::MAX_SEQ_LEN;
use mini_vllm::weights::{Weights, load_weights};

fn main() {
    let mut weights = Weights {};
    #[cfg(feature = "cuda")]
    {
        use cuda_core::{CudaContext, DeviceBuffer};
        use cuda_device::kernel;
    }
    load_weights(&mut weights);
}
