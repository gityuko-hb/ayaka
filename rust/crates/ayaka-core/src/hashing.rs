//! 16-byte BLAKE2b prefix chain hashing matching `python/ayaka/kvcache/prefix/hashing.py`
//! byte-for-byte.

use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};
use rustc_hash::FxHashMap;

use crate::error::CoreError;
use crate::types::Digest16;

/// Version of the cached KV format; folded into every root digest.
pub const CACHE_FORMAT_VERSION: u32 = 2;

/// Digest byte width (16 bytes).
pub const DIGEST_SIZE: usize = Digest16::LEN;

type Blake2b16 = Blake2b<U16>;

/// Identity parameters folded into every prefix chain root digest, apart from tenant salt.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ChainRoot {
    pub model_id: String,
    pub dtype: String,
    pub codec: String,
    pub block_size: u32,
    pub lookahead: u32,
    pub adapter_id: String,
    pub weights_revision: String,
    pub num_loops: u32,
    pub host_codec: String,
}

impl ChainRoot {
    /// Construct a `ChainRoot` with default v2 fields (`lookahead=0`, empty adapter/revision,
    /// `num_loops=1`, `host_codec="raw"`).
    pub fn new(
        model_id: impl Into<String>,
        dtype: impl Into<String>,
        codec: impl Into<String>,
        block_size: u32,
    ) -> Result<Self, CoreError> {
        if block_size == 0 {
            return Err(CoreError::InvalidArgument(
                "block_size must be >= 1".to_string(),
            ));
        }
        Ok(Self {
            model_id: model_id.into(),
            dtype: dtype.into(),
            codec: codec.into(),
            block_size,
            lookahead: 0,
            adapter_id: String::new(),
            weights_revision: String::new(),
            num_loops: 1,
            host_codec: "raw".to_string(),
        })
    }

    /// Validate invariants matching Python `ChainRoot.__post_init__`.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.block_size == 0 {
            return Err(CoreError::InvalidArgument(
                "block_size must be >= 1".to_string(),
            ));
        }
        if self.num_loops == 0 {
            return Err(CoreError::InvalidArgument(
                "num_loops must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

#[inline]
fn update_field(hasher: &mut Blake2b16, data: &[u8]) {
    let len = u32::try_from(data.len()).expect("field length fits in u32");
    hasher.update(len.to_le_bytes());
    hasher.update(data);
}

#[inline]
fn finalize16(hasher: Blake2b16) -> Digest16 {
    let raw = hasher.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&raw);
    Digest16(bytes)
}

pub fn root_digest_v1(root: &ChainRoot, salt: Option<&str>) -> Digest16 {
    let mut hasher = Blake2b16::new();
    update_field(&mut hasher, root.model_id.as_bytes());
    update_field(&mut hasher, root.dtype.as_bytes());
    update_field(&mut hasher, root.codec.as_bytes());
    hasher.update(root.block_size.to_le_bytes());
    hasher.update(1u32.to_le_bytes());
    hasher.update(root.lookahead.to_le_bytes());
    update_field(&mut hasher, salt.unwrap_or("").as_bytes());
    finalize16(hasher)
}

/// Compute the root digest for `root` and optional tenant `salt`.
///
/// `None` and `Some("")` produce identical digests, matching Python `root_digest`.
pub fn root_digest(root: &ChainRoot, salt: Option<&str>) -> Digest16 {
    let mut hasher = Blake2b16::new();
    update_field(&mut hasher, root.model_id.as_bytes());
    update_field(&mut hasher, root.dtype.as_bytes());
    update_field(&mut hasher, root.codec.as_bytes());
    hasher.update(root.block_size.to_le_bytes());
    hasher.update(CACHE_FORMAT_VERSION.to_le_bytes());
    hasher.update(root.lookahead.to_le_bytes());
    update_field(&mut hasher, root.adapter_id.as_bytes());
    update_field(&mut hasher, root.weights_revision.as_bytes());
    hasher.update(root.num_loops.to_le_bytes());
    update_field(&mut hasher, root.host_codec.as_bytes());
    update_field(&mut hasher, salt.unwrap_or("").as_bytes());
    finalize16(hasher)
}

/// Build per-block auxiliary bytes for blocks overlapping multimodal `(token_offset, token_count)`
/// spans with the default (1, 1, 1) grid. For other grids pass Python-framed metadata.
pub fn image_span_block_aux(
    image_spans: &[(usize, usize)],
    image_digests: &[&str],
    block_size: usize,
) -> Result<FxHashMap<usize, Vec<u8>>, CoreError> {
    if block_size == 0 {
        return Err(CoreError::InvalidArgument(
            "block_size must be >= 1".to_string(),
        ));
    }
    if image_spans.len() != image_digests.len() {
        return Err(CoreError::InvalidArgument(format!(
            "image_spans ({}) and image_digests ({}) must have the same length",
            image_spans.len(),
            image_digests.len()
        )));
    }
    let mut out: FxHashMap<usize, Vec<u8>> = FxHashMap::default();
    for (&(start_tok, token_count), &img_sha256) in image_spans.iter().zip(image_digests.iter()) {
        if img_sha256.is_empty() {
            return Err(CoreError::InvalidArgument(
                "image digest must be nonempty".into(),
            ));
        }
        let count = u32::try_from(token_count)
            .map_err(|_| CoreError::InvalidArgument("image too large".into()))?;
        let end_tok = start_tok
            .checked_add(token_count)
            .ok_or_else(|| CoreError::InvalidArgument("image span overflow".into()))?;
        if end_tok <= start_tok {
            continue;
        }
        let first_blk = start_tok / block_size;
        let last_blk = (end_tok - 1) / block_size;
        for blk_idx in first_blk..=last_blk {
            let blk_start = blk_idx * block_size;
            let offset_in_media = blk_start.saturating_sub(start_tok);
            let entry = format!("mm:{img_sha256}:{offset_in_media}");
            let bytes = entry.as_bytes();
            let buf = out.entry(blk_idx).or_default();
            let len = u32::try_from(bytes.len()).expect("entry length fits in u32");
            buf.extend_from_slice(&len.to_le_bytes());
            buf.extend_from_slice(bytes);
            let offset = i64::try_from(start_tok as i128 - blk_start as i128)
                .map_err(|_| CoreError::InvalidArgument("image offset too large".into()))?;
            buf.extend_from_slice(&offset.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            for _ in 0..3 {
                buf.extend_from_slice(&1u32.to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Append block chain digests for `tokens` into `out` without intermediate allocations.
///
/// Matches `python/ayaka/kvcache/prefix/hashing.py::chain_digests` byte-for-byte.
pub fn chain_digests_into(
    parent: Digest16,
    tokens: &[u32],
    block_size: usize,
    lookahead: usize,
    aux: &[u8],
    block_aux: Option<&FxHashMap<usize, Vec<u8>>>,
    out: &mut Vec<Digest16>,
) {
    if block_size == 0 || tokens.len() <= lookahead {
        return;
    }
    let usable = tokens.len() - lookahead;
    let full = usable / block_size;
    if full == 0 {
        return;
    }
    out.reserve(full);
    let mut previous = parent;
    for index in 0..full {
        let mut hasher = Blake2b16::new();
        let metadata = block_aux.and_then(|map| map.get(&index));
        if metadata.is_some() {
            hasher.update(b"ayaka.block.v2\0");
        }
        hasher.update(previous.as_bytes());
        let start = index * block_size;
        let end = start + block_size + lookahead;
        for &tok in &tokens[start..end] {
            hasher.update(tok.to_le_bytes());
        }
        if let Some(bytes) = metadata {
            update_field(&mut hasher, aux);
            update_field(&mut hasher, bytes);
        } else {
            hasher.update(aux);
        }
        previous = finalize16(hasher);
        out.push(previous);
    }
}

/// Compute block chain digests for `tokens` from `parent`.
pub fn chain_digests(
    parent: Digest16,
    tokens: &[u32],
    block_size: usize,
    lookahead: usize,
    aux: &[u8],
    block_aux: Option<&FxHashMap<usize, Vec<u8>>>,
) -> Vec<Digest16> {
    let mut out = Vec::new();
    chain_digests_into(
        parent, tokens, block_size, lookahead, aux, block_aux, &mut out,
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_root_and_chain_digests_byte_for_byte() {
        let r1 = ChainRoot::new("qwen3-8b", "bf16", "raw", 4).unwrap();
        let d1_none = root_digest(&r1, None);
        let d1_empty = root_digest(&r1, Some(""));
        let d1_salt = root_digest(&r1, Some("tenant-a"));

        assert_eq!(d1_none.to_hex(), "ecc3d0c1db55b11eea9c6c08f777e316");
        assert_eq!(d1_empty, d1_none);
        assert_eq!(d1_salt.to_hex(), "b0eb82b28246d81e2305f74b2b31f87d");

        let r2 = ChainRoot {
            model_id: "glm-5.4".to_string(),
            dtype: "fp16".to_string(),
            codec: "fp8_e4m3".to_string(),
            block_size: 4,
            lookahead: 2,
            adapter_id: "lora-1".to_string(),
            weights_revision: "rev42".to_string(),
            num_loops: 2,
            host_codec: "wht_int4".to_string(),
        };
        let d2 = root_digest(&r2, Some("s1"));
        assert_eq!(d2.to_hex(), "74d331276b0b54f8bb77e471f9817c3b");

        let toks = [10u32, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        let c1 = chain_digests(d1_none, &toks, 4, 0, b"", None);
        assert_eq!(c1.len(), 2);
        assert_eq!(c1[0].to_hex(), "0a6d157dbbbb814d88c3b5bf135d2186");
        assert_eq!(c1[1].to_hex(), "2f8aa0ceb5e830bf17687fa8aae10f63");

        let c2 = chain_digests(d2, &toks, 4, 2, b"", None);
        assert_eq!(c2.len(), 2);
        assert_eq!(c2[0].to_hex(), "7a459a76599e337a0e351bc45d2a134b");
        assert_eq!(c2[1].to_hex(), "8e1df7063877b0b3cc1ee0f94d657a43");

        let aux_map = image_span_block_aux(&[(2, 5)], &["deadbeef"], 4).unwrap();
        let c3 = chain_digests(d1_salt, &toks, 4, 0, b"global-aux", Some(&aux_map));
        assert_eq!(c3.len(), 2);
        assert_eq!(c3[0].to_hex(), "808a69ffd257079e5af1a1312b4b7e8f");
        assert_eq!(c3[1].to_hex(), "e15db959bd150b2402e89bc84297234b");
    }
}
