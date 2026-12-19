//! Stateless `HashPrefixMatcher` matching `python/ayaka/kvcache/prefix/hash_cache.py`.

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::error::CoreError;
use crate::hashing::{chain_digests_into, root_digest, root_digest_v1, ChainRoot};
use crate::ledger::BlockLedger;
use crate::types::{BlockId, Digest16};

const ROOT_MEMO_LIMIT: usize = 1024;

/// Result of one prefix lookup across all KV groups.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixMatch {
    /// Prompt tokens whose KV is reused (always `< tokens.len()` when non-zero).
    pub num_tokens: usize,
    /// Full blocks reused, identical across every group.
    pub num_blocks: usize,
    /// Root digest of the chain.
    pub root: Digest16,
    /// Digest of every full prompt block, matched or not.
    pub digests: Vec<Digest16>,
    /// Matched block ids per group, each of length `num_blocks`.
    pub blocks: Vec<Vec<BlockId>>,
}

impl PrefixMatch {
    /// Whether at least one full block was matched.
    #[inline]
    pub const fn hit(&self) -> bool {
        self.num_blocks > 0
    }
}

/// Matches full prompt blocks by their 16-byte BLAKE2b hash chain across `BlockLedger` pools.
#[derive(Clone, Debug)]
pub struct HashPrefixMatcher {
    identity: ChainRoot,
    roots: FxHashMap<String, Digest16>,
    format_version: u32,
}

impl HashPrefixMatcher {
    /// Construct a matcher for `identity` (v2 root layout by default).
    pub fn new(identity: ChainRoot) -> Result<Self, CoreError> {
        Self::with_format_version(identity, 2)
    }

    /// Construct a matcher for `identity` using `format_version` (`1` = main v1, `2` = v2).
    pub fn with_format_version(
        identity: ChainRoot,
        format_version: u32,
    ) -> Result<Self, CoreError> {
        identity.validate()?;
        Ok(Self {
            identity,
            roots: FxHashMap::default(),
            format_version,
        })
    }

    #[inline]
    pub fn identity(&self) -> &ChainRoot {
        &self.identity
    }

    #[inline]
    pub const fn block_size(&self) -> usize {
        self.identity.block_size as usize
    }

    #[inline]
    pub const fn lookahead(&self) -> usize {
        self.identity.lookahead as usize
    }

    /// Memoized root digest for `salt` (`None` and `Some("")` share the same key).
    pub fn root(&mut self, salt: Option<&str>) -> Digest16 {
        let key = salt.unwrap_or("");
        if let Some(&found) = self.roots.get(key) {
            return found;
        }
        let digest = if self.format_version == 1 {
            root_digest_v1(&self.identity, salt)
        } else {
            root_digest(&self.identity, salt)
        };
        if self.roots.len() >= ROOT_MEMO_LIMIT {
            self.roots.clear();
        }
        self.roots.insert(key.to_string(), digest);
        digest
    }

    /// Compute full-block digests of `tokens` chained from `parent`.
    pub fn digests(&self, parent: Digest16, tokens: &[u32]) -> Vec<Digest16> {
        let mut out = Vec::new();
        chain_digests_into(
            parent,
            tokens,
            self.block_size(),
            self.lookahead(),
            b"",
            None,
            &mut out,
        );
        out
    }

    /// Find the longest contiguous prefix of full blocks present in every ledger.
    ///
    /// Returns `CoreError::Engine` if a digest is registered in only a subset of ledgers.
    /// When the entire prompt matches, the last block is held back so the forward pass still
    /// runs on at least one token (exact parity with Python `HashPrefixCache.match`).
    pub fn match_pools(
        &mut self,
        ledgers: &[BlockLedger],
        tokens: &[u32],
        salt: Option<&str>,
        aux: &[u8],
        block_aux: Option<&FxHashMap<usize, Vec<u8>>>,
    ) -> Result<PrefixMatch, CoreError> {
        let root = self.root(salt);
        let mut digests = Vec::new();
        chain_digests_into(
            root,
            tokens,
            self.block_size(),
            self.lookahead(),
            aux,
            block_aux,
            &mut digests,
        );

        let num_groups = ledgers.len();
        let mut matched: Vec<Vec<BlockId>> = (0..num_groups).map(|_| Vec::new()).collect();
        let mut row_ids: SmallVec<[BlockId; 8]> = SmallVec::with_capacity(num_groups);

        for &digest in &digests {
            row_ids.clear();
            for ledger in ledgers {
                if let Some(bid) = ledger.lookup(digest) {
                    row_ids.push(bid);
                }
            }
            if row_ids.len() != num_groups {
                if !row_ids.is_empty() {
                    return Err(CoreError::Engine(
                        "a block digest is registered in some KV groups only".to_string(),
                    ));
                }
                break;
            }
            for (group, &bid) in row_ids.iter().enumerate() {
                matched[group].push(bid);
            }
        }

        let mut count = matched.first().map_or(0, Vec::len);
        if count > 0 && count * self.block_size() >= tokens.len() {
            count -= 1;
            for group_ids in &mut matched {
                group_ids.truncate(count);
            }
        }

        Ok(PrefixMatch {
            num_tokens: count * self.block_size(),
            num_blocks: count,
            root,
            digests,
            blocks: matched,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_pools_exact_full_prompt_backs_off_one_block() {
        let root = ChainRoot::new("qwen3-8b", "bf16", "raw", 4).unwrap();
        let mut matcher = HashPrefixMatcher::new(root).unwrap();
        let mut g0 = BlockLedger::new(8).unwrap();
        let mut g1 = BlockLedger::new(8).unwrap();

        let tokens: Vec<u32> = (1..=8).collect();
        let first = matcher
            .match_pools(&[g0.clone(), g1.clone()], &tokens, None, b"", None)
            .unwrap();
        assert_eq!(first.num_blocks, 0);
        assert_eq!(first.digests.len(), 2);

        // Register both blocks in both groups.
        for &d in &first.digests {
            let b0 = g0.allocate().unwrap();
            let b1 = g1.allocate().unwrap();
            assert!(g0.register(b0, d).unwrap());
            assert!(g1.register(b1, d).unwrap());
            g0.free(b0).unwrap();
            g1.free(b1).unwrap();
        }

        // Exact 8-token prompt (2 full blocks) must back off to 1 block (4 tokens).
        let exact = matcher
            .match_pools(&[g0.clone(), g1.clone()], &tokens, None, b"", None)
            .unwrap();
        assert_eq!(exact.num_blocks, 1);
        assert_eq!(exact.num_tokens, 4);
        assert_eq!(exact.blocks[0], vec![BlockId(1)]);
        assert_eq!(exact.blocks[1], vec![BlockId(1)]);

        // Adding 1 trailing token allows matching both full blocks (8 tokens).
        let longer: Vec<u32> = (1..=9).collect();
        let hit2 = matcher
            .match_pools(&[g0, g1], &longer, None, b"", None)
            .unwrap();
        assert_eq!(hit2.num_blocks, 2);
        assert_eq!(hit2.num_tokens, 8);
        assert_eq!(hit2.blocks[0], vec![BlockId(1), BlockId(2)]);
        assert_eq!(hit2.blocks[1], vec![BlockId(1), BlockId(2)]);
    }
}
