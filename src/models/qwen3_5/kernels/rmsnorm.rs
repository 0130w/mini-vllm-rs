use cuda_core::{CudaContext, DeviceBuffer, simt::LaunchConfig};
use cuda_host::cuda_module;

use crate::{model::Tensor, models::qwen3_5::weights};

#[cuda_module]
pub(crate) mod rmsnorm {
    #[kernel]
    pub fn rmsnorm_kernel() {}
}

fn output_elements(rows: usize, cols: usize) -> u32 {
    let num_elems = rows
        .checked_mul(cols)
        .expect("rmsnorm output size overflow");
    u32::try_from(num_elems).expect("rmsnorm output exceeds launch helper range")
}

pub fn rmsnorm_forward(
    ctx: &Arc<CudaContext>,
    hidden: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Tensor {
    // hidden [seq_len, hidden_size]
    let &[seq_len, hidden_size] = hidden.shape();
    let hidden = hidden.as_bf16_bits();
    let weight = weight.as_bf16_bits();
    assert_eq!(
        hidden.context(),
        ctx,
        "hidden belongs to a different CUDA context"
    );
    assert_eq!(
        weight.context(),
        ctx,
        "weight belongs to a different CUDA context"
    );

    let num_elems = output_elements(seq_len, hidden_size);
    let stream = ctx.default_stream();
    let output =
        DeviceBuffer::zeroed(&stream, num_elems as usize).expect("allocate rmsnorm output failed");
    let module = rmsnorm::load(ctx).expect("load rmsnorm CUDA kernel failed");

    unsafe { module.rmsnorm_kernel(&stream, LaunchConfig::for_num_elems(num_elems)) }
        .expect("launch rmsnorm kernel failed");

    stream
        .synchronize()
        .expect("rmsnorm kernel excution failed");

    Tensor::from_bf16_bits(output, vec![seq_len, hidden_size])
}
