use std::{
    fs::File,
    io::{Read, Result},
};

#[cfg(feature = "cuda")]
use cuda_core::{CudaContext, DeviceBuffer};
use cuda_device::kernel;

use mini_vllm::constants::MAX_SEQ_LEN;

#[derive(serde::Deserialize, Debug)]
struct TensorInfo {
    dtype: String,
    shape: Vec<u64>,
    #[serde(rename = "data_offsets")]
    offsets: [u64; 2],
}

fn main() {
    let mut weights = Weights {};
    load_weights(&mut weights);
}
