use super::*;

#[test]
fn two_blocks_of_either_kernel_fit_an_sm() {
    // Turing has 64 KiB of shared memory an SM, and both kernels ask
    // for two blocks there.
    for m in SLOT_TILES {
        assert!(ffn_shared_bytes(m) * 2 <= 65_536, "gate/up at {m} slots");
        assert!(down_shared_bytes(m) * 2 <= 65_536, "down at {m} slots");
    }
}
