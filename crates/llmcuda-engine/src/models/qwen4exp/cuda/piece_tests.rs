use super::{MIN_PARTIAL_ROWS, next_piece};

fn cut(mut left: usize, widest: usize) -> Vec<usize> {
    let mut out = Vec::new();
    while left > 0 {
        let take = next_piece(left, widest);
        assert!(take > 0 && take <= left && take <= widest.max(1));
        out.push(take);
        left -= take;
    }
    out
}

#[test]
fn a_prompt_is_cut_into_wide_pieces_where_it_can_be() {
    assert_eq!(MIN_PARTIAL_ROWS, 64);
    assert_eq!(cut(1855, 2048), [1855]);
    assert_eq!(cut(2048, 2048), [2048]);
    // A tail under the minimum is taken out of the piece before it.
    assert_eq!(cut(2058, 2048), [1994, 64]);
    assert_eq!(cut(4096 + 63, 2048), [2048, 2047, 64]);
    assert_eq!(cut(64, 2048), [64]);
    // Under the minimum there is no wide piece to be had.
    assert_eq!(cut(63, 2048), [32, 16, 8, 4, 2, 1]);
    assert_eq!(cut(1, 2048), [1]);
    // A runtime with no wide pass cuts in powers of two.
    assert_eq!(cut(100, 32), [32, 32, 32, 4]);
    for len in 1..5000 {
        for widest in [1, 8, 64, 512, 2048] {
            let pieces = cut(len, widest);
            assert_eq!(pieces.iter().sum::<usize>(), len);
            if widest >= 2 * MIN_PARTIAL_ROWS && len >= MIN_PARTIAL_ROWS {
                assert!(
                    pieces.iter().all(|&p| p >= MIN_PARTIAL_ROWS),
                    "{len} {widest}"
                );
            }
        }
    }
}
