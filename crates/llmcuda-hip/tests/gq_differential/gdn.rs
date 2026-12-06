//! The Gated DeltaNet's glue.

use super::*;

/// The Gated DeltaNet glue: the causal convolution over two passes (the
/// carried state between them), the decay and beta gates, and the
/// sigmoid-gated RMS norm, against `llmcuda_kernels`' conv and norm and the
/// reference's `delta_net` arithmetic.
#[test]
fn gated_deltanet_glue_matches_the_reference() {
    use llmcuda_kernels::conv::causal_depthwise_conv1d;
    use llmcuda_kernels::norm::{rms_norm, sigmoid, silu, softplus};
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let kernels = GqKernels::new(&ctx, &[], &[]).expect("compiles");
    let mut rng = Rng(19);
    let (key_dim, value_dim, kernel, vh, d) = (256usize, 512usize, 4usize, 4usize, 128usize);
    let channels = 2 * key_dim + value_dim;
    let stride = channels + value_dim;
    let weight: Vec<f32> = (0..channels * kernel).map(|_| rng.uniform()).collect();
    let dw = Hip::upload(&stream, &weight).unwrap();
    let dstate = Hip::alloc_zeros::<f32>(&stream, channels * (kernel - 1)).unwrap();
    let mut host_state = vec![0f32; channels * (kernel - 1)];
    for t in [5usize, 1, 2, 9] {
        let qkvz: Vec<f32> = (0..t * stride).map(|_| rng.uniform()).collect();
        let dx = Hip::upload(&stream, &qkvz).unwrap();
        let q = Hip::alloc_zeros::<f32>(&stream, t * key_dim).unwrap();
        let k = Hip::alloc_zeros::<f32>(&stream, t * key_dim).unwrap();
        let v = Hip::alloc_zeros::<f32>(&stream, t * value_dim).unwrap();
        kernels
            .gdn_conv(
                &stream,
                Span::of(&dx, &stream),
                stride,
                (key_dim, value_dim),
                Span::of(&dw, &stream),
                Span::of(&dstate, &stream),
                (
                    Span::of(&q, &stream),
                    Span::of(&k, &stream),
                    Span::of(&v, &stream),
                ),
                t,
                kernel,
            )
            .unwrap();
        let qkv: Vec<f32> = qkvz
            .chunks(stride)
            .flat_map(|r| r[..channels].iter().copied())
            .collect();
        let (conv, next) = causal_depthwise_conv1d(&qkv, &weight, &host_state, t, channels, kernel);
        host_state = next;
        let conv: Vec<f32> = conv.into_iter().map(silu).collect();
        let mut got = vec![0f32; t * channels];
        let (gq, gk, gv) = (
            Hip::download(&stream, &q).unwrap(),
            Hip::download(&stream, &k).unwrap(),
            Hip::download(&stream, &v).unwrap(),
        );
        for p in 0..t {
            got[p * channels..][..key_dim].copy_from_slice(&gq[p * key_dim..][..key_dim]);
            got[p * channels + key_dim..][..key_dim].copy_from_slice(&gk[p * key_dim..][..key_dim]);
            got[p * channels + 2 * key_dim..][..value_dim]
                .copy_from_slice(&gv[p * value_dim..][..value_dim]);
        }
        compare(&format!("convolution over {t}"), &got, &conv);
        compare(
            "carried state",
            &Hip::download(&stream, &dstate).unwrap(),
            &host_state,
        );

        // Gates.
        let ba: Vec<f32> = (0..t * 2 * vh).map(|_| rng.uniform() * 4.0).collect();
        let dt: Vec<f32> = (0..vh).map(|_| rng.uniform()).collect();
        let av: Vec<f32> = (0..vh).map(|_| -(rng.uniform() + 1.5)).collect();
        let (dba, ddt, da) = (
            Hip::upload(&stream, &ba).unwrap(),
            Hip::upload(&stream, &dt).unwrap(),
            Hip::upload(&stream, &av).unwrap(),
        );
        let beta = Hip::alloc_zeros::<f32>(&stream, t * vh).unwrap();
        let decay = Hip::alloc_zeros::<f32>(&stream, t * vh).unwrap();
        kernels
            .gdn_gates(
                &stream,
                Span::of(&dba, &stream),
                Span::of(&ddt, &stream),
                Span::of(&da, &stream),
                Span::of(&beta, &stream),
                Span::of(&decay, &stream),
                t,
                vh,
            )
            .unwrap();
        let want_beta: Vec<f32> = (0..t * vh)
            .map(|i| sigmoid(ba[(i / vh) * 2 * vh + i % vh]))
            .collect();
        let want_decay: Vec<f32> = (0..t * vh)
            .map(|i| softplus(ba[(i / vh) * 2 * vh + vh + i % vh] + dt[i % vh]) * av[i % vh])
            .collect();
        compare("beta", &Hip::download(&stream, &beta).unwrap(), &want_beta);
        compare(
            "log decay",
            &Hip::download(&stream, &decay).unwrap(),
            &want_decay,
        );

        // Gated norm.
        let out: Vec<f32> = (0..t * vh * d).map(|_| rng.uniform()).collect();
        let norm: Vec<f32> = (0..d).map(|_| 1.0 + 0.3 * rng.uniform()).collect();
        let (dout, dnorm) = (
            Hip::upload(&stream, &out).unwrap(),
            Hip::upload(&stream, &norm).unwrap(),
        );
        let gated = Hip::alloc_zeros::<f32>(&stream, t * vh * d).unwrap();
        kernels
            .gdn_norm_gate(
                &stream,
                Span::of(&dout, &stream),
                Span::of(&dx, &stream),
                stride,
                channels,
                Span::of(&dnorm, &stream),
                Span::of(&gated, &stream),
                t,
                (vh, d),
                1e-6,
            )
            .unwrap();
        let mut want = vec![0f32; t * vh * d];
        for p in 0..t {
            for h in 0..vh {
                let r = rms_norm(&out[(p * vh + h) * d..][..d], &norm, 1e-6);
                for j in 0..d {
                    let z = qkvz[p * stride + channels + h * d + j];
                    want[(p * vh + h) * d + j] = r[j] * sigmoid(z);
                }
            }
        }
        compare(
            "gated norm",
            &Hip::download(&stream, &gated).unwrap(),
            &want,
        );
    }
}
