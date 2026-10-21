use std::{
    fs::File,
    io::{Read, Result},
};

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

struct Weights {}

/// read safetensor files
fn load_weights(weights: &mut Weights) -> Result<()> {
    let model_path: &str = "models/qwen-3.5-0.8B/model.safetensors-00001-of-00001.safetensors";
    let mut safetensors_file = File::open(model_path)?;
    // safetensors file header_size is exactly 8 bytes
    let mut bytes = [0u8; 8];
    safetensors_file.read_exact(&mut bytes)?;
    let header_size = u64::from_le_bytes(bytes);
    let header_size = usize::try_from(header_size)
        .map_err(|_| std::io::Error::other("header size exceed usize"))?;
    // read header
    let mut bytes = vec![0u8; header_size];
    safetensors_file.read_exact(&mut bytes)?;
    let mut header: serde_json::Value = serde_json::from_slice(&bytes)?;
    if let Some(object) = header.as_object_mut() {
        // "__metadata__" stores additional info
        object.remove("__metadata__");
    }
    let tensors: std::collections::HashMap<String, TensorInfo> = serde_json::from_value(header)?;
    let data_size = tensors
        .values()
        .map(|tensor| tensor.offsets[1])
        .max()
        .unwrap_or(0);
    let data_size = usize::try_from(data_size)
        .map_err(|_| std::io::Error::other("header size exceed usize"))?;

    let ctx =
        CudaContext::new(0).map_err(|_| std::io::Error::other("unable to create cuda context"))?;
    let stream = ctx.default_stream();
    let tensors_data_cpu = vec![0u8; data_size];
    let tensors_data_gpu = DeviceBuffer::from_host(&stream, &tensors_data_cpu)
        .map_err(|_| std::io::Error::other("unable to push data to stream"))?;

    let module = unsafe {};

    Ok(())
}

fn main() {
    let mut weights = Weights {};
    load_weights(&mut weights);
}
