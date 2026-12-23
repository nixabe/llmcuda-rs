use super::RowPlan;

#[test]
fn a_plan_covers_each_patch_once_and_each_window_in_one_run() {
    // 70x42 patches: six windows of 32, four of them partial.
    let mut plan = RowPlan::default();
    plan.build(70, 42, 32, 2, 1);
    assert_eq!(plan.windows, [1024, 1024, 192, 320, 320, 60]);
    let mut seen = plan.rows.clone();
    seen.sort_unstable();
    assert_eq!(seen, (0..70 * 42).collect::<Vec<_>>());
    // A token's four rows are its 2x2 cell, raster.
    assert_eq!(&plan.rows[..4], &[0, 1, 70, 71]);
    // Every output token is placed once.
    let mut tokens: Vec<usize> = plan
        .runs
        .iter()
        .flat_map(|&(_, to, len)| to..to + len)
        .collect();
    tokens.sort_unstable();
    assert_eq!(tokens, (0..35 * 21).collect::<Vec<_>>());
}

#[test]
fn a_pair_s_token_is_four_pooled_groups_of_four() {
    let mut plan = RowPlan::default();
    plan.build(8, 4, 32, 2, 2);
    // Token 0 covers columns 0..4 of rows 0..4; its first group is the
    // top-left 2x2, its second the top-right.
    assert_eq!(&plan.rows[..8], &[0, 1, 8, 9, 2, 3, 10, 11]);
    assert_eq!(plan.runs, [(0, 0, 2)]);
}
