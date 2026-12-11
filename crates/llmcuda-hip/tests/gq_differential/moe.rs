//! The routed experts: routing, the sort, and the mixture.

use super::*;

#[test]
fn a_routed_mixture_matches_the_reference() {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let (gate_ty, down_ty) = (GgmlType::Iq2S, GgmlType::Iq3S);
    let kernels = GqKernels::new(&ctx, &[], &[format(gate_ty), format(down_ty)]).expect("compiles");
    let mut rng = Rng(13);
    let (experts, k, hidden, inter) = (16usize, 4usize, 512usize, 256usize);
    let gate_b = random_blocks(gate_ty, experts * inter, hidden, &mut rng);
    let up_b = random_blocks(gate_ty, experts * inter, hidden, &mut rng);
    let down_b = random_blocks(down_ty, experts * hidden, inter, &mut rng);
    let gate = llmcuda_kernels::quant::dequantize_tensor(gate_ty, &gate_b).unwrap();
    let up = llmcuda_kernels::quant::dequantize_tensor(gate_ty, &up_b).unwrap();
    let down = llmcuda_kernels::quant::dequantize_tensor(down_ty, &down_b).unwrap();
    let (dg, du, dd) = (
        Hip::upload(&stream, &gate_b).unwrap(),
        Hip::upload(&stream, &up_b).unwrap(),
        Hip::upload(&stream, &down_b).unwrap(),
    );
    // A step, a window of rows (a pair a chunk, several pairs an expert),
    // and passes in chunks of eight.
    for tokens in [1usize, 5, 8, 9, 37] {
        let x: Vec<f32> = (0..tokens * hidden).map(|_| rng.uniform()).collect();
        let logits: Vec<f32> = (0..tokens * experts).map(|_| rng.uniform() * 3.0).collect();
        let pairs = tokens * k;
        let width = GqKernels::moe_width(tokens);
        let max_chunks = GqKernels::max_chunks(pairs, experts, width);
        let dx = Hip::upload(&stream, &x).unwrap();
        let dl = Hip::upload(&stream, &logits).unwrap();
        let ids = Hip::alloc_zeros::<i32>(&stream, pairs).unwrap();
        let wts = Hip::alloc_zeros::<f32>(&stream, pairs).unwrap();
        let sorted = Hip::alloc_zeros::<i32>(&stream, pairs).unwrap();
        let chunks = Hip::alloc_zeros::<i32>(&stream, 3 * max_chunks).unwrap();
        let nchunks = Hip::alloc_zeros::<i32>(&stream, 1).unwrap();
        let yx = Hip::alloc_zeros::<u8>(&stream, tokens * hidden / 32 * Q8_1_BYTES).unwrap();
        let act = Hip::alloc_zeros::<f32>(&stream, pairs * inter).unwrap();
        let ya = Hip::alloc_zeros::<u8>(&stream, pairs * inter / 32 * Q8_1_BYTES).unwrap();
        let eo = Hip::alloc_zeros::<f32>(&stream, pairs * hidden).unwrap();
        let out = Hip::alloc_zeros::<f32>(&stream, tokens * hidden).unwrap();
        let mg = Matrix {
            at: Span::of(&dg, &stream),
            ty: format(gate_ty),
            rows: inter,
            cols: hidden,
        };
        let mu = Matrix {
            at: Span::of(&du, &stream),
            ty: format(gate_ty),
            rows: inter,
            cols: hidden,
        };
        let md = Matrix {
            at: Span::of(&dd, &stream),
            ty: format(down_ty),
            rows: hidden,
            cols: inter,
        };
        kernels
            .route(
                &stream,
                Span::of(&dl, &stream),
                tokens,
                experts,
                k,
                Span::of(&ids, &stream),
                Span::of(&wts, &stream),
            )
            .unwrap();
        let grouped = kernels
            .sort(
                &stream,
                Span::of(&ids, &stream),
                pairs,
                experts,
                width,
                Span::of(&sorted, &stream),
                Span::of(&chunks, &stream),
                Span::of(&nchunks, &stream),
            )
            .unwrap();
        kernels
            .quantize(
                &stream,
                Span::of(&dx, &stream),
                hidden,
                hidden,
                tokens,
                Span::of(&yx, &stream),
            )
            .unwrap();
        kernels
            .experts(
                &stream,
                Some(&mg),
                &mu,
                Span::of(&yx, &stream),
                k,
                &grouped,
                Span::of(&act, &stream),
            )
            .unwrap();
        kernels
            .quantize(
                &stream,
                Span::of(&act, &stream),
                inter,
                inter,
                pairs,
                Span::of(&ya, &stream),
            )
            .unwrap();
        kernels
            .experts(
                &stream,
                None,
                &md,
                Span::of(&ya, &stream),
                1,
                &grouped,
                Span::of(&eo, &stream),
            )
            .unwrap();
        kernels
            .combine(
                &stream,
                Span::of(&eo, &stream),
                Span::of(&wts, &stream),
                None,
                None,
                Span::of(&out, &stream),
                tokens,
                hidden,
                k,
            )
            .unwrap();
        let got_ids = Hip::download(&stream, &ids).unwrap();
        let got = Hip::download(&stream, &out).unwrap();

        let mut want = vec![0f32; tokens * hidden];
        for t in 0..tokens {
            let route = llmcuda_kernels::moe::router::route_token(
                &logits[t * experts..(t + 1) * experts],
                k,
            );
            let ids_t: Vec<i32> = route.expert_ids.iter().map(|&e| e as i32).collect();
            assert_eq!(
                &got_ids[t * k..(t + 1) * k],
                &ids_t[..],
                "token {t}'s experts"
            );
            let xt = &x[t * hidden..(t + 1) * hidden];
            for (s, &e) in route.expert_ids.iter().enumerate() {
                let e = e as usize;
                let g = reference(
                    &gate[e * inter * hidden..(e + 1) * inter * hidden],
                    xt,
                    inter,
                    hidden,
                    1,
                );
                let u = reference(
                    &up[e * inter * hidden..(e + 1) * inter * hidden],
                    xt,
                    inter,
                    hidden,
                    1,
                );
                let h: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                let d = reference(
                    &down[e * hidden * inter..(e + 1) * hidden * inter],
                    &h,
                    hidden,
                    inter,
                    1,
                );
                for (o, v) in want[t * hidden..(t + 1) * hidden].iter_mut().zip(d) {
                    *o += route.weights[s] * v;
                }
            }
        }
        compare(&format!("mixture over {tokens} tokens"), &got, &want);
    }
}

#[test]
fn a_routed_mixture_on_the_wave_matrix_matches_the_reference() {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let (gate_ty, down_ty) = (GgmlType::Iq2S, GgmlType::Iq3Xxs);
    let kernels = GqKernels::new(&ctx, &[], &[format(gate_ty), format(down_ty)]).expect("compiles");
    let mut rng = Rng(31);
    let (experts, k, hidden, inter) = (16usize, 4usize, 512usize, 256usize);
    let gate_b = random_blocks(gate_ty, experts * inter, hidden, &mut rng);
    let up_b = random_blocks(gate_ty, experts * inter, hidden, &mut rng);
    let down_b = random_blocks(down_ty, experts * hidden, inter, &mut rng);
    let gate = llmcuda_kernels::quant::dequantize_tensor(gate_ty, &gate_b).unwrap();
    let up = llmcuda_kernels::quant::dequantize_tensor(gate_ty, &up_b).unwrap();
    let down = llmcuda_kernels::quant::dequantize_tensor(down_ty, &down_b).unwrap();
    let (dg, du, dd) = (
        Hip::upload(&stream, &gate_b).unwrap(),
        Hip::upload(&stream, &up_b).unwrap(),
        Hip::upload(&stream, &down_b).unwrap(),
    );
    let width = llmcuda_hip::kernels::gq::MMA_CHUNK;
    // Some experts with one pair, some with a chunk part full, some with
    // several chunks.
    for tokens in [3usize, 37, 150, 700] {
        let x: Vec<f32> = (0..tokens * hidden).map(|_| rng.uniform()).collect();
        let logits: Vec<f32> = (0..tokens * experts).map(|_| rng.uniform() * 3.0).collect();
        let pairs = tokens * k;
        let max_chunks = GqKernels::max_chunks(pairs, experts, width);
        let dx = Hip::upload(&stream, &x).unwrap();
        let dl = Hip::upload(&stream, &logits).unwrap();
        let ids = Hip::alloc_zeros::<i32>(&stream, pairs).unwrap();
        let wts = Hip::alloc_zeros::<f32>(&stream, pairs).unwrap();
        let sorted = Hip::alloc_zeros::<i32>(&stream, pairs).unwrap();
        let chunks = Hip::alloc_zeros::<i32>(&stream, 3 * max_chunks).unwrap();
        let nchunks = Hip::alloc_zeros::<i32>(&stream, 1).unwrap();
        let act = Hip::alloc_zeros::<f32>(&stream, pairs * inter).unwrap();
        let eo = Hip::alloc_zeros::<f32>(&stream, pairs * hidden).unwrap();
        let out = Hip::alloc_zeros::<f32>(&stream, tokens * hidden).unwrap();
        let mat = |at, ty, rows, cols| Matrix {
            at,
            ty: format(ty),
            rows,
            cols,
        };
        let (mg, mu, md) = (
            mat(Span::of(&dg, &stream), gate_ty, inter, hidden),
            mat(Span::of(&du, &stream), gate_ty, inter, hidden),
            mat(Span::of(&dd, &stream), down_ty, hidden, inter),
        );
        kernels
            .route(
                &stream,
                Span::of(&dl, &stream),
                tokens,
                experts,
                k,
                Span::of(&ids, &stream),
                Span::of(&wts, &stream),
            )
            .unwrap();
        let grouped = kernels
            .sort(
                &stream,
                Span::of(&ids, &stream),
                pairs,
                experts,
                width,
                Span::of(&sorted, &stream),
                Span::of(&chunks, &stream),
                Span::of(&nchunks, &stream),
            )
            .unwrap();
        // The activations in binary16 (the buffer is twice what they
        // take), as the gate and up product leaves its own in `act`.
        let dh = Hip::alloc_zeros::<f32>(&stream, tokens * hidden).unwrap();
        kernels
            .to_half(
                &stream,
                Span::of(&dx, &stream),
                hidden,
                hidden,
                tokens,
                Span::of(&dh, &stream),
            )
            .unwrap();
        kernels
            .experts_mma(
                &stream,
                Some(&mg),
                &mu,
                Span::of(&dh, &stream),
                hidden,
                k,
                &grouped,
                Span::of(&act, &stream),
            )
            .unwrap();
        kernels
            .experts_mma(
                &stream,
                None,
                &md,
                Span::of(&act, &stream),
                inter,
                1,
                &grouped,
                Span::of(&eo, &stream),
            )
            .unwrap();
        kernels
            .combine(
                &stream,
                Span::of(&eo, &stream),
                Span::of(&wts, &stream),
                None,
                None,
                Span::of(&out, &stream),
                tokens,
                hidden,
                k,
            )
            .unwrap();
        let got = Hip::download(&stream, &out).unwrap();
        let mut want = vec![0f32; tokens * hidden];
        for t in 0..tokens {
            let route = llmcuda_kernels::moe::router::route_token(
                &logits[t * experts..(t + 1) * experts],
                k,
            );
            let xt = &x[t * hidden..(t + 1) * hidden];
            for (s, &e) in route.expert_ids.iter().enumerate() {
                let e = e as usize;
                let stack = |w: &[f32], rows, cols, x: &[f32]| {
                    reference(&w[e * rows * cols..(e + 1) * rows * cols], x, rows, cols, 1)
                };
                let g = stack(&gate, inter, hidden, xt);
                let u = stack(&up, inter, hidden, xt);
                let h: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                let d = stack(&down, hidden, inter, &h);
                for (o, v) in want[t * hidden..(t + 1) * hidden].iter_mut().zip(d) {
                    *o += route.weights[s] * v;
                }
            }
        }
        compare(
            &format!("mixture over {tokens} tokens (wave matrix)"),
            &got,
            &want,
        );
    }
}

/// Routing and the expert sort alone, at qwen4exp's 256 experts and past
/// the 256 the short router holds (600), at decode's one token and wider:
/// the experts and the order of the sorted pairs and chunks exactly, the
/// weights to the reference's rounding. Every fourth logit repeats its
/// neighbour's, so ties are broken as the reference breaks them.
#[test]
fn routing_and_the_expert_sort_match_the_reference() {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let kernels = GqKernels::new(&ctx, &[], &[]).expect("compiles");
    let mut rng = Rng(59);
    let k = 8;
    for experts in [256usize, 600] {
        for tokens in [1usize, 37, 300, 1700] {
            let mut logits: Vec<f32> = (0..tokens * experts).map(|_| rng.uniform() * 4.0).collect();
            for i in (1..logits.len()).step_by(4) {
                logits[i] = logits[i - 1];
            }
            let pairs = tokens * k;
            for width in [1usize, 8, 16, 64] {
                let max_chunks = GqKernels::max_chunks(pairs, experts, width);
                let dl = Hip::upload(&stream, &logits).unwrap();
                let ids = Hip::alloc_zeros::<i32>(&stream, pairs).unwrap();
                let wts = Hip::alloc_zeros::<f32>(&stream, pairs).unwrap();
                let sorted = Hip::alloc_zeros::<i32>(&stream, pairs).unwrap();
                let chunks = Hip::alloc_zeros::<i32>(&stream, 3 * max_chunks).unwrap();
                let nchunks = Hip::alloc_zeros::<i32>(&stream, 1).unwrap();
                kernels
                    .route(
                        &stream,
                        Span::of(&dl, &stream),
                        tokens,
                        experts,
                        k,
                        Span::of(&ids, &stream),
                        Span::of(&wts, &stream),
                    )
                    .unwrap();
                kernels
                    .sort(
                        &stream,
                        Span::of(&ids, &stream),
                        pairs,
                        experts,
                        width,
                        Span::of(&sorted, &stream),
                        Span::of(&chunks, &stream),
                        Span::of(&nchunks, &stream),
                    )
                    .unwrap();
                let got_ids = Hip::download(&stream, &ids).unwrap();
                let got_wts = Hip::download(&stream, &wts).unwrap();
                let mut want_wts = Vec::new();
                for t in 0..tokens {
                    let route = llmcuda_kernels::moe::router::route_token(
                        &logits[t * experts..][..experts],
                        k,
                    );
                    let want: Vec<i32> = route.expert_ids.iter().map(|&e| e as i32).collect();
                    assert_eq!(
                        got_ids[t * k..][..k],
                        want[..],
                        "{experts} experts, token {t} of {tokens}"
                    );
                    want_wts.extend(route.weights);
                }
                for (g, w) in got_wts.iter().zip(&want_wts) {
                    assert!((g - w).abs() < 1e-5, "weights {g} against {w}");
                }
                // The sort: pairs by expert ascending, each expert's pairs in
                // order, then its chunks of `width`.
                let mut want_sorted = Vec::new();
                let mut want_chunks = Vec::new();
                for e in 0..experts as i32 {
                    let first = want_sorted.len();
                    want_sorted.extend((0..pairs as i32).filter(|&p| got_ids[p as usize] == e));
                    let n = want_sorted.len() - first;
                    for c in (0..n).step_by(width) {
                        want_chunks.extend([e, (first + c) as i32, width.min(n - c) as i32]);
                    }
                }
                let n = Hip::download(&stream, &nchunks).unwrap()[0] as usize;
                assert_eq!(n * 3, want_chunks.len(), "chunks at width {width}");
                assert_eq!(Hip::download(&stream, &sorted).unwrap(), want_sorted);
                assert_eq!(
                    Hip::download(&stream, &chunks).unwrap()[..3 * n],
                    want_chunks[..]
                );
                // The sort in blocks, into buffers of its own: the same
                // pairs, chunks and count.
                let sorted = Hip::alloc_zeros::<i32>(&stream, pairs).unwrap();
                let chunks = Hip::alloc_zeros::<i32>(&stream, 3 * max_chunks).unwrap();
                let nchunks = Hip::alloc_zeros::<i32>(&stream, 1).unwrap();
                let work =
                    Hip::alloc_zeros::<i32>(&stream, GqKernels::sort_work_len(pairs, experts))
                        .unwrap();
                kernels
                    .sort_blocks(
                        &stream,
                        Span::of(&ids, &stream),
                        pairs,
                        experts,
                        width,
                        Span::of(&sorted, &stream),
                        Span::of(&chunks, &stream),
                        Span::of(&nchunks, &stream),
                        Span::of(&work, &stream),
                    )
                    .unwrap();
                let n = Hip::download(&stream, &nchunks).unwrap()[0] as usize;
                assert_eq!(
                    n * 3,
                    want_chunks.len(),
                    "chunks at width {width}, in blocks"
                );
                assert_eq!(Hip::download(&stream, &sorted).unwrap(), want_sorted);
                assert_eq!(
                    Hip::download(&stream, &chunks).unwrap()[..3 * n],
                    want_chunks[..]
                );
            }
            println!(
                "route and sort: {tokens} tokens over {experts} experts, widths to 64, both sorts"
            );
        }
    }
}

/// The cache of host-resident experts: over steps whose experts repeat as a
/// text's do, the slots the kernel gives are the reference's, its tables
/// are the reference's after every step, and each slot holds its expert's
/// bytes — from a stack whose experts are an odd number of bytes, at a
/// length that ends mid-thread, read at an odd address.
#[test]
fn the_expert_cache_assigns_and_fills_as_the_reference() {
    if !llmcuda_hip::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let kernels = GqKernels::new(&ctx, &[], &[]).expect("compiles");
    let mut rng = Rng(83);
    let (experts, k) = (256usize, 8usize);
    // A Q8_0 stack of 3 rows of 4,256 values an expert: 14,364 bytes, which
    // is no multiple of the 64 a thread copies.
    let ty = GgmlType::Q8_0;
    let (rows, cols) = (3usize, 4256usize);
    let expert_bytes = rows * cols / 32 * 34;
    assert!(!expert_bytes.is_multiple_of(64));
    let mut stack: Vec<u8> = vec![0; 1];
    stack.extend((0..experts * expert_bytes).map(|_| rng.next() as u8));
    let dstack = Hip::upload(&stream, &stack).unwrap();
    for slots in [32usize, 64, 96, 256] {
        let mut want = llmcuda_kernels::moe::ExpertCache::new(experts, slots);
        let slot_of = Hip::upload(&stream, &want.slot_of).unwrap();
        let expert_of = Hip::upload(&stream, &want.expert_of).unwrap();
        let stamp = Hip::upload(&stream, &want.stamp).unwrap();
        let clock = Hip::alloc_zeros::<i32>(&stream, 1).unwrap();
        let mut dids = Hip::alloc_zeros::<i32>(&stream, k).unwrap();
        let slot_ids = Hip::alloc_zeros::<i32>(&stream, k).unwrap();
        let copies = Hip::alloc_zeros::<i32>(&stream, 2 * k).unwrap();
        let ncopy = Hip::alloc_zeros::<i32>(&stream, 1).unwrap();
        let cache = Hip::alloc_zeros::<u8>(&stream, slots * expert_bytes).unwrap();
        let src = Matrix {
            at: Span::of(&dstack, &stream).skip::<u8>(1),
            ty: format(ty),
            rows,
            cols,
        };
        let mut last: Vec<i32> = Vec::new();
        let (mut hits, mut asked) = (0usize, 0usize);
        for step in 0..300 {
            // Half of a step's experts are the step before's, the rest drawn
            // from a few dozen: a cache of 32 both hits and evicts.
            let mut ids: Vec<i32> = Vec::new();
            for &id in last.iter().take(k / 2) {
                ids.push(id);
            }
            while ids.len() < k {
                let id = (rng.next() % if step % 7 == 0 { 256 } else { 48 }) as i32;
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            last.clone_from(&ids);
            last.rotate_left(step % k);
            Hip::copy_from_host(&stream, &ids, &mut dids, 0).unwrap();
            kernels
                .cache_admit(
                    &stream,
                    Span::of(&dids, &stream),
                    k,
                    experts,
                    slots,
                    [
                        Span::of(&slot_of, &stream),
                        Span::of(&expert_of, &stream),
                        Span::of(&stamp, &stream),
                        Span::of(&clock, &stream),
                    ],
                    Span::of(&slot_ids, &stream),
                    Span::of(&copies, &stream),
                    Span::of(&ncopy, &stream),
                )
                .unwrap();
            kernels
                .cache_fill(
                    &stream,
                    &src,
                    experts,
                    Span::of(&cache, &stream),
                    slots,
                    k,
                    Span::of(&copies, &stream),
                    Span::of(&ncopy, &stream),
                )
                .unwrap();
            let (want_slots, want_copies) = want.admit(&ids);
            asked += k;
            hits += k - want_copies.len();
            let got_slots = Hip::download(&stream, &slot_ids).unwrap();
            assert_eq!(
                got_slots, want_slots,
                "{slots} slots, step {step}: the ids' slots"
            );
            let n = Hip::download(&stream, &ncopy).unwrap()[0] as usize;
            let got_copies = Hip::download(&stream, &copies).unwrap();
            let got_copies: Vec<(i32, i32)> = (0..n)
                .map(|j| (got_copies[2 * j], got_copies[2 * j + 1]))
                .collect();
            assert_eq!(
                got_copies, want_copies,
                "{slots} slots, step {step}: the copies"
            );
            if step % 50 == 49 {
                assert_eq!(Hip::download(&stream, &slot_of).unwrap(), want.slot_of);
                assert_eq!(Hip::download(&stream, &expert_of).unwrap(), want.expert_of);
                assert_eq!(Hip::download(&stream, &stamp).unwrap(), want.stamp);
                assert_eq!(Hip::download(&stream, &clock).unwrap()[0], want.clock);
                let held = Hip::download(&stream, &cache).unwrap();
                for (slot, &expert) in want.expert_of.iter().enumerate() {
                    if expert < 0 {
                        continue;
                    }
                    let from = 1 + expert as usize * expert_bytes;
                    assert!(
                        held[slot * expert_bytes..(slot + 1) * expert_bytes]
                            == stack[from..from + expert_bytes],
                        "{slots} slots, step {step}: slot {slot} is not expert {expert}"
                    );
                }
            }
        }
        println!(
            "{slots} slots: {hits} of {asked} experts held ({:.0}%), tables and bytes equal",
            100.0 * hits as f64 / asked as f64
        );
    }
}
