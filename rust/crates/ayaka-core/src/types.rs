//! Strong newtypes for blocks, 16-byte BLAKE2b digests, and generational request keys.

use core::fmt;
use core::hash::{Hash, Hasher};

use crate::error::CoreError;

/// Fixed 16-byte BLAKE2b prefix chain digest.
///
/// Uses a zero-allocation fast hash XORing the two little-endian `u64` halves,
/// since BLAKE2b output bytes are already uniformly distributed.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Default)]
pub struct Digest16(pub [u8; 16]);

impl Digest16 {
    /// Digest byte length (16 bytes, matching `ayaka.kvcache.prefix.hashing.DIGEST_SIZE`).
    pub const LEN: usize = 16;

    /// Construct from a 16-byte slice.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, CoreError> {
        let arr: [u8; 16] = bytes.try_into().map_err(|_| {
            CoreError::InvalidArgument(format!(
                "expected {}-byte digest, got {} bytes",
                Self::LEN,
                bytes.len()
            ))
        })?;
        Ok(Self(arr))
    }

    /// Borrow the underlying 16-byte array.
    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    /// Format as lowercase hexadecimal string.
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(32);
        for &byte in &self.0 {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
        out
    }
}

impl Hash for Digest16 {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        let lo = u64::from_le_bytes([
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5], self.0[6], self.0[7],
        ]);
        let hi = u64::from_le_bytes([
            self.0[8], self.0[9], self.0[10], self.0[11], self.0[12], self.0[13], self.0[14],
            self.0[15],
        ]);
        state.write_u64(lo ^ hi);
    }
}

impl fmt::Debug for Digest16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest16({})", self.to_hex())
    }
}

/// Physical KV block identifier within a group's pool.
///
/// `BlockId::PADDING` (`BlockId(0)`) is permanently reserved as the padding block.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default, Debug)]
pub struct BlockId(pub u32);

impl BlockId {
    /// Reserved padding block id (always 0, never allocated, referenced, or cached).
    pub const PADDING: Self = Self(0);

    /// Whether this block id is the reserved padding block.
    #[inline]
    pub const fn is_padding(self) -> bool {
        self.0 == 0
    }

    /// Convert to array index.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Generational arena key for live requests, avoiding `String` lookups on hot paths.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default, Debug)]
pub struct ReqKey {
    /// Slot index in the roster slab.
    pub idx: u32,
    /// Monotonic generation counter for ABA safety.
    pub gen: u32,
}

impl ReqKey {
    /// Construct a new generational request key.
    #[inline]
    pub const fn new(idx: u32, gen: u32) -> Self {
        Self { idx, gen }
    }
}
