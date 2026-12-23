//! What a DFlash2 draft pass works out on the host, for every trunk and
//! backend that runs one.

use llmcuda_model::Dflash2Config;

/// Rows a draft pass over several blocks takes at most, and so blocks.
pub(crate) const MAX_BLOCK_ROWS: usize = 16;

/// The drafter's sizes and constants, as its launches take them.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DraftSizes {
    /// Hidden width.
    pub(crate) n: usize,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    /// Of one head.
    pub(crate) dim: usize,
    /// Of a row's queries.
    pub(crate) qd: usize,
    /// Of a row's keys, and of its values.
    pub(crate) kv: usize,
    pub(crate) ffn: usize,
    /// Of a row's dynamic convolution weights.
    pub(crate) conv: usize,
    /// Channels that share one.
    pub(crate) group: usize,
    /// Positions a row attends, itself among them.
    pub(crate) window: usize,
    /// Of the selector's pairwise term.
    pub(crate) rank: usize,
    /// Candidates a row.
    pub(crate) top_k: usize,
    pub(crate) vocab: usize,
    pub(crate) eps: f32,
    pub(crate) theta: f32,
}

impl DraftSizes {
    pub(crate) fn new(c: &Dflash2Config) -> Self {
        Self {
            n: c.hidden_size as usize,
            heads: c.num_q_heads as usize,
            kv_heads: c.num_kv_heads as usize,
            dim: c.head_dim as usize,
            qd: c.q_dim() as usize,
            kv: c.kv_dim() as usize,
            ffn: c.ffn_size as usize,
            conv: c.conv_dim() as usize,
            group: c.conv_group as usize,
            window: c.sliding_window as usize,
            rank: c.selector_rank as usize,
            top_k: c.selector_top_k as usize,
            vocab: c.vocab_size as usize,
            eps: c.rms_eps,
            theta: c.rope_theta,
        }
    }
}

/// One sequence's block, as asked for.
pub(crate) struct WantedBlock {
    /// The committed token: the block's first row.
    pub(crate) id_last: i32,
    /// Tokens to draft after it.
    pub(crate) n_draft: usize,
    /// Whether its context reaches its position.
    pub(crate) reached: bool,
}

/// One block that drafts, and where its rows are among the pass's.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LiveBlock {
    /// Its index among the blocks asked for.
    pub(crate) index: usize,
    pub(crate) first: usize,
    /// The committed token and its drafts.
    pub(crate) rows: usize,
}

/// The blocks of a pass that draft.
#[derive(Debug)]
pub(crate) struct BlockLayout {
    live: [LiveBlock; MAX_BLOCK_ROWS],
    lives: usize,
    /// Rows of all of them.
    pub(crate) rows: usize,
}

impl BlockLayout {
    /// Lay the blocks that draft one after another: those that ask for
    /// tokens and whose context reaches them. At most one trained block of
    /// rows in all.
    pub(crate) fn new(
        c: &Dflash2Config,
        wanted: impl Iterator<Item = WantedBlock>,
    ) -> Result<Self, &'static str> {
        let block_size = c.block_size as usize;
        let mut layout = Self {
            live: [LiveBlock::default(); MAX_BLOCK_ROWS],
            lives: 0,
            rows: 0,
        };
        for (index, block) in wanted.enumerate() {
            if block.n_draft == 0 || !block.reached {
                continue;
            }
            if block.n_draft >= block_size {
                return Err("a draft is between one token and the block less one");
            }
            if block.id_last < 0 || block.id_last as u32 >= c.vocab_size {
                return Err("the committed token is outside the vocabulary");
            }
            let rows = block.n_draft + 1;
            if layout.rows + rows > block_size.min(MAX_BLOCK_ROWS) {
                return Err("more rows than one draft pass takes");
            }
            layout.live[layout.lives] = LiveBlock {
                index,
                first: layout.rows,
                rows,
            };
            layout.lives += 1;
            layout.rows += rows;
        }
        Ok(layout)
    }

    pub(crate) fn blocks(&self) -> &[LiveBlock] {
        &self.live[..self.lives]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Dflash2Config {
        Dflash2Config {
            num_layers: 1,
            hidden_size: 256,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            ffn_size: 512,
            rms_eps: 1e-6,
            rope_theta: 1e4,
            sliding_window: 128,
            causal: false,
            target_layers: vec![1],
            block_size: 8,
            conv_kernel: 3,
            conv_group: 32,
            selector_rank: 16,
            selector_top_k: 8,
            mask_token: 9,
            vocab_size: 10,
        }
    }

    fn wanted(id_last: i32, n_draft: usize, reached: bool) -> WantedBlock {
        WantedBlock {
            id_last,
            n_draft,
            reached,
        }
    }

    #[test]
    fn blocks_that_draft_nothing_take_no_rows() {
        let asked = [
            wanted(1, 0, true),
            wanted(2, 3, true),
            wanted(3, 2, false),
            wanted(4, 2, true),
        ];
        let layout = BlockLayout::new(&config(), asked.into_iter()).unwrap();
        let laid: Vec<_> = layout
            .blocks()
            .iter()
            .map(|b| (b.index, b.first, b.rows))
            .collect();
        assert_eq!(laid, [(1, 0, 4), (3, 4, 3)]);
        assert_eq!(layout.rows, 7);
    }

    #[test]
    fn a_pass_takes_one_trained_block_of_rows() {
        let c = config();
        let lay = |asked: Vec<WantedBlock>| BlockLayout::new(&c, asked.into_iter());
        assert!(lay(vec![wanted(1, 7, true)]).is_ok());
        assert!(lay(vec![wanted(1, 8, true)]).is_err());
        assert!(lay(vec![wanted(1, 4, true), wanted(1, 3, true)]).is_err());
        assert!(lay(vec![wanted(10, 1, true)]).is_err());
        assert!(lay(vec![wanted(-1, 1, true)]).is_err());
    }
}
