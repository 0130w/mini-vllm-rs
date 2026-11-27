use std::sync::Arc;

use cuda_core::{CudaContext, DeviceBuffer, simt::LaunchConfig};
use cuda_host::cuda_module;

use crate::tensor::Tensor;

#[cuda_module]
pub(crate) mod embeddings {
    use cuda_device::convert::{bf16_to_f32, f32_to_bf16_rne};
    use cuda_device::{DisjointSlice, kernel, thread};

    #[kernel]
    pub fn qwen_3_5_embedding(
        token_ids: &[u32],
        embedding_weight: &[u16],
        mut output: DisjointSlice<u16>,
        hidden_size: usize,
    ) {
        // output[token_pos, col] = weight[token_ids[token_pos], col]
        // suppose one thread only move one element
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(elem) = output.get_mut(idx) {
            let token_pos = i / hidden_size;
            let col = i % hidden_size;
            let token_id = token_ids[token_pos] as usize;
            let weight_idx = token_id * hidden_size + col;
            *elem = embedding_weight[weight_idx];
        }
    }

    #[kernel]
    pub fn embedding_proj_to_vocab(
        hidden: &[u16],
        embedding_weight: &[u16],
        mut output: DisjointSlice<u16>,
        hidden_size: usize,
        vocab_size: usize,
    ) {
        // Each thread computes logits[token_pos, vocab_id] from two BF16 rows.
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(elem) = output.get_mut(idx) {
            let hidden_start = (i / vocab_size) * hidden_size;
            let weight_start = (i % vocab_size) * hidden_size;
            let mut logit = 0.0_f32;
            for k in 0..hidden_size {
                logit += bf16_to_f32(hidden[hidden_start + k])
                    * bf16_to_f32(embedding_weight[weight_start + k]);
            }
            *elem = f32_to_bf16_rne(logit);
        }
    }
}

fn matrix_shape(tensor: &Tensor) -> [usize; 2] {
    let &[rows, cols] = tensor.shape() else {
        panic!("expected a matrix, got shape {:?}", tensor.shape());
    };
    assert!(rows > 0 && cols > 0, "matrix dimensions must be nonzero");
    [rows, cols]
}

fn output_elements(rows: usize, cols: usize) -> u32 {
    let len = rows
        .checked_mul(cols)
        .expect("embedding output size overflow");
    u32::try_from(len).expect("embedding output exceeds launch helper range")
}

pub fn embedding_forward(ctx: &Arc<CudaContext>, token_ids: &[u32], weight: &Tensor) -> Tensor {
    let [vocab_size, hidden_size] = matrix_shape(weight);
    let weight = weight.as_bf16_bits();
    assert_eq!(
        weight.context(),
        ctx,
        "weight belongs to a different CUDA context"
    );
    assert!(!token_ids.is_empty());
    assert!(
        token_ids
            .iter()
            .all(|&token_id| (token_id as usize) < vocab_size)
    );

    let num_elems = output_elements(token_ids.len(), hidden_size);

    let stream = ctx.default_stream();
    let token_ids_dev =
        DeviceBuffer::from_host(&stream, token_ids).expect("upload token IDs failed");
    let mut output = DeviceBuffer::zeroed(&stream, num_elems as usize)
        .expect("allocate embedding output failed");

    let module = embeddings::load(ctx).expect("load embedding CUDA module failed");

    unsafe {
        module.qwen_3_5_embedding(
            &stream,
            LaunchConfig::for_num_elems(num_elems),
            &token_ids_dev,
            weight,
            &mut output,
            hidden_size,
        )
    }
    .expect("launch embedding kernel failed");

    stream
        .synchronize()
        .expect("embedding kernel execution failed");

    Tensor::from_bf16_bits(output, vec![token_ids.len(), hidden_size])
}

pub fn embedding_proj_to_vocab(ctx: &Arc<CudaContext>, hidden: &Tensor, weight: &Tensor) -> Tensor {
    let [seq_len, hidden_size] = matrix_shape(hidden);
    let [vocab_size, weight_width] = matrix_shape(weight);
    assert_eq!(
        hidden_size, weight_width,
        "hidden and weight widths must match"
    );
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

    let num_elems = output_elements(seq_len, vocab_size);
    let stream = ctx.default_stream();
    let mut logits =
        DeviceBuffer::zeroed(&stream, num_elems as usize).expect("allocate logits failed");
    let module = embeddings::load(ctx).expect("load embedding CUDA module failed");
    unsafe {
        module.embedding_proj_to_vocab(
            &stream,
            LaunchConfig::for_num_elems(num_elems),
            hidden,
            weight,
            &mut logits,
            hidden_size,
            vocab_size,
        )
    }
    .expect("launch vocabulary projection failed");
    stream.synchronize().expect("vocabulary projection failed");
    Tensor::from_bf16_bits(logits, vec![seq_len, vocab_size])
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;

    #[test]
    fn embedding_lookup_small() {
        let ctx = CudaContext::new(0).expect("create CUDA context failed");
        let stream = ctx.default_stream();

        let weight_values = [
            1.0f32, 2.0, 3.0, 4.0, // token 0
            11.0, 12.0, 13.0, 14.0, // token 1
            21.0, 22.0, 23.0, 24.0, // token 2
        ];

        let weight_bits: Vec<u16> = weight_values
            .iter()
            .map(|&x| bf16::from_f32(x).to_bits())
            .collect();

        let weight_dev =
            DeviceBuffer::from_host(&stream, &weight_bits).expect("upload test weights failed");

        let token_ids = [2u32, 0, 2, 1];

        let weight = Tensor::from_bf16_bits(weight_dev, vec![3, 4]);
        let output = embedding_forward(&ctx, &token_ids, &weight);
        assert_eq!(output.shape(), &[token_ids.len(), 4]);
        let output_host = output
            .as_bf16_bits()
            .to_host_vec(&stream)
            .expect("download embedding output failed");

        let expected: Vec<u16> = token_ids
            .iter()
            .flat_map(|&id| {
                let start = id as usize * 4;
                weight_bits[start..start + 4].iter().copied()
            })
            .collect();

        assert_eq!(output_host, expected);
    }

    #[test]
    fn project_hidden_to_vocab() {
        let ctx = CudaContext::new(0).expect("create CUDA context failed");
        let stream = ctx.default_stream();
        let tensor = |values: &[f32], shape| {
            let bits: Vec<_> = values
                .iter()
                .map(|&x| bf16::from_f32(x).to_bits())
                .collect();
            Tensor::from_bf16_bits(DeviceBuffer::from_host(&stream, &bits).unwrap(), shape)
        };
        let hidden = tensor(&[1.0, 1.0, 1.0, -1.0, 2.0, 0.5], vec![2, 3]);
        let weight_rows = [
            [256.0, 1.0, -256.0], // first logit needs FP32 accumulation
            [-0.5, 1.0, 2.0],
            [0.0, 2.0, -1.0],
            [2.0, 0.0, 4.0],
        ];
        let weight = tensor(weight_rows.as_flattened(), vec![4, 3]);

        let logits = embedding_proj_to_vocab(&ctx, &hidden, &weight);
        assert_eq!(logits.shape(), &[2, 4]);
        let bits = logits.as_bf16_bits().to_host_vec(&stream).unwrap();
        let expected = [1.0, 2.5, 1.0, 6.0, -382.0, 3.5, 3.5, 0.0];
        assert_eq!(bits, expected.map(|x| bf16::from_f32(x).to_bits()));
    }
}
