use super::*;
use crate::cache::pinned::Pinned;
use llmcuda_model::config::LayerKind;

#[test]
fn snapshots_copy_each_half_in_its_own_row_width() {
    if !llmcuda_cuda::device::driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return;
    }
    let Ok(ctx) = Cuda::open(0) else {
        println!("SKIPPED: could not create CUDA context");
        return;
    };
    let stream = Cuda::default_stream(&ctx);
    // One q8_0 block per position: 32 codes and one scale are 17 words,
    // against 32 for the binary16 half.
    let formats = KvFormats {
        k: KvFormat::Q8_0,
        v: KvFormat::F16,
    };
    let (kv_dim, max_seq) = (32, 8);
    let mut source = KvCache::with_formats(&stream, kv_dim, max_seq, formats).unwrap();
    let mut destination = KvCache::with_formats(&stream, kv_dim, max_seq, formats).unwrap();
    assert_eq!(source.row_words(), (17, 32));
    assert_eq!(source.bytes(), (max_seq * (17 + 32) * 2) as u64);
    let keys: Vec<u16> = (0..max_seq * 17).map(|i| i as u16 + 7).collect();
    let values: Vec<u16> = (0..max_seq * 32).map(|i| i as u16 + 3000).collect();
    Cuda::copy_from_host(&stream, &keys, &mut source.k, 0).unwrap();
    Cuda::copy_from_host(&stream, &values, &mut source.v, 0).unwrap();
    // SAFETY: snapshot_range_into writes every element that is read.
    let mut prefix = unsafe {
        HostKvPrefix {
            k: Pinned::new::<Cuda>(&ctx, max_seq * 17).unwrap(),
            v: Pinned::new::<Cuda>(&ctx, max_seq * 32).unwrap(),
        }
    };
    let (start, positions) = (2, 7);
    source
        .snapshot_range_into(&stream, start, positions, &mut prefix)
        .unwrap();
    destination
        .restore_prefix(&stream, &prefix, start, positions)
        .unwrap();
    for (device, expected, row) in [(&destination.k, &keys, 17), (&destination.v, &values, 32)] {
        let actual = Cuda::download(&stream, device).unwrap();
        let live = start * row..positions * row;
        assert_eq!(&actual[live.clone()], &expected[live.clone()]);
        assert!(actual[..live.start].iter().all(|&w| w == 0));
        assert!(actual[live.end..].iter().all(|&w| w == 0));
    }
}

#[test]
fn partial_snapshot_copies_only_live_kv_and_keeps_cross_stream_ordering() {
    if !llmcuda_cuda::device::driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return;
    }
    let ctx = match Cuda::open(0) {
        Ok(ctx) => ctx,
        Err(error) => {
            println!("SKIPPED: could not create CUDA context: {error}");
            return;
        }
    };
    let capture = Cuda::new_stream(&ctx).unwrap();
    let restore = Cuda::new_stream(&ctx).unwrap();
    let mut source = KvCache::with_kv_dim(&capture, 8, 8).unwrap();
    let mut destination = KvCache::with_kv_dim(&restore, 8, 8).unwrap();
    let keys: Vec<u16> = (0..64).map(|i| i + 10).collect();
    let values: Vec<u16> = (0..64).map(|i| i + 1000).collect();
    Cuda::copy_from_host(&capture, &keys, &mut source.k, 0).unwrap();
    Cuda::copy_from_host(&capture, &values, &mut source.v, 0).unwrap();
    // SAFETY: initialize all host elements before any access or transfer.
    let mut prefix = unsafe {
        HostKvPrefix {
            k: Pinned::new::<Cuda>(&ctx, 64).unwrap(),
            v: Pinned::new::<Cuda>(&ctx, 64).unwrap(),
        }
    };
    for (start, positions) in [(0, 0), (1, 4), (0, 8)] {
        Cuda::host_slice_mut(prefix.k.on_mut::<Cuda>().unwrap())
            .unwrap()
            .fill(0x5a5a);
        Cuda::host_slice_mut(prefix.v.on_mut::<Cuda>().unwrap())
            .unwrap()
            .fill(0x5a5a);
        Cuda::copy_from_host(&restore, &[0xcdabu16; 64], &mut destination.k, 0).unwrap();
        Cuda::copy_from_host(&restore, &[0xcdabu16; 64], &mut destination.v, 0).unwrap();
        source
            .snapshot_range_into(&capture, start, positions, &mut prefix)
            .unwrap();
        // No host synchronization between capture and restoration: the
        // pinned event must carry the dependency to the second stream.
        destination
            .restore_prefix(&restore, &prefix, start, positions)
            .unwrap();
        Cuda::synchronize(&restore).unwrap();
        let first = start * 8;
        let elements = (positions - start) * 8;
        for (host, device, expected) in [
            (&prefix.k, &destination.k, &keys),
            (&prefix.v, &destination.v, &values),
        ] {
            let host = Cuda::host_slice(host.on::<Cuda>().unwrap()).unwrap();
            assert_eq!(&host[..elements], &expected[first..first + elements]);
            assert!(host[elements..].iter().all(|&v| v == 0x5a5a));
            let actual = Cuda::download(&restore, device).unwrap();
            Cuda::synchronize(&restore).unwrap();
            assert_eq!(
                &actual[first..first + elements],
                &expected[first..first + elements]
            );
            assert!(actual[..first].iter().all(|&v| v == 0xcdab));
            assert!(actual[first + elements..].iter().all(|&v| v == 0xcdab));
        }
    }
}
#[test]
fn the_attention_layers_are_the_ten_the_pattern_implies() {
    let config = ModelConfig::qwen3_6_35b_a3b();
    let layers: Vec<u32> = attention_layers(&config).collect();
    assert_eq!(layers, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
    assert_eq!(layers.len(), 10);
    for &l in &layers {
        assert_eq!(config.layer_kind(l), LayerKind::GatedAttention);
    }
    // And nothing else is.
    for l in 0..config.num_layers {
        assert_eq!(
            layers.contains(&l),
            config.layer_kind(l) == LayerKind::GatedAttention,
            "layer {l} disagrees with ModelConfig::layer_kind",
        );
    }
}

#[test]
fn a_lazy_repack_is_built_once_and_shared() {
    let slot = Mutex::new(None);
    let first = shared_or_try_init(&slot, || Ok::<_, ()>(17)).unwrap();
    let second = shared_or_try_init(&slot, || Ok::<_, ()>(99)).unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(*second, 17);
}

#[test]
fn a_failed_lazy_repack_can_be_retried() {
    let slot = Mutex::new(None);
    assert!(shared_or_try_init::<u32, _>(&slot, || Err("failed")).is_err());
    let recovered = shared_or_try_init(&slot, || Ok::<_, &str>(23)).unwrap();
    assert_eq!(*recovered, 23);
}
