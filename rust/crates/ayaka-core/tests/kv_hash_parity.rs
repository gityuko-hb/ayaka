#![forbid(unsafe_code)]

//! Byte-for-byte Digest16 and BlockLedger parity tests against Python `ayaka.kvcache`.

use ayaka_core::{
    chain_digests, image_span_block_aux, root_digest, BlockId, BlockLedger, BlockTable, ChainRoot,
    HashPrefixMatcher, ReqKey,
};

#[test]
fn digest16_v2_fields_and_multimodal_aux_match_python() {
    let r1 = ChainRoot::new("qwen3-8b", "bf16", "raw", 4).unwrap();
    let d1_none = root_digest(&r1, None);
    let d1_salt = root_digest(&r1, Some("tenant-a"));
    assert_eq!(d1_none.to_hex(), "ecc3d0c1db55b11eea9c6c08f777e316");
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
    assert_eq!(
        c1.iter().map(|d| d.to_hex()).collect::<Vec<_>>(),
        vec![
            "0a6d157dbbbb814d88c3b5bf135d2186",
            "2f8aa0ceb5e830bf17687fa8aae10f63",
        ]
    );

    let c2 = chain_digests(d2, &toks, 4, 2, b"", None);
    assert_eq!(
        c2.iter().map(|d| d.to_hex()).collect::<Vec<_>>(),
        vec![
            "7a459a76599e337a0e351bc45d2a134b",
            "8e1df7063877b0b3cc1ee0f94d657a43",
        ]
    );

    let aux = image_span_block_aux(&[(2, 5)], &["deadbeef"], 4).unwrap();
    let c3 = chain_digests(d1_salt, &toks, 4, 0, b"global-aux", Some(&aux));
    assert_eq!(
        c3.iter().map(|d| d.to_hex()).collect::<Vec<_>>(),
        vec![
            "808a69ffd257079e5af1a1312b4b7e8f",
            "e15db959bd150b2402e89bc84297234b",
        ]
    );
}

#[test]
fn ledger_table_prefix_multi_group_end_to_end() {
    let root = ChainRoot::new("qwen3-8b", "bf16", "raw", 4).unwrap();
    let mut matcher = HashPrefixMatcher::new(root).unwrap();
    let mut ledgers = vec![BlockLedger::new(10).unwrap(), BlockLedger::new(10).unwrap()];
    let mut table = BlockTable::new(2, 4, 8).unwrap();

    let prompt_a: Vec<u32> = (100..113).collect(); // 13 tokens -> 3 full blocks + 1 tail
    let m0 = matcher
        .match_pools(&ledgers, &prompt_a, Some("t1"), b"", None)
        .unwrap();
    assert!(!m0.hit());
    assert_eq!(m0.digests.len(), 3);

    let req_a = ReqKey::new(0, 1);
    table.acquire(req_a).unwrap();
    for (g, ledger) in ledgers.iter_mut().enumerate() {
        let mut allocated = Vec::new();
        ledger.allocate_batch(4, &mut allocated).unwrap();
        for (i, &digest) in m0.digests.iter().enumerate() {
            assert!(ledger.register(allocated[i], digest).unwrap());
        }
        table.append(req_a, g, &allocated).unwrap();
    }

    // Release req_a: blocks return in leaf-first order (tail uncached to head, cached leaf->root to tail).
    for (g, ledger) in ledgers.iter_mut().enumerate() {
        let blocks = table.blocks(req_a, g).unwrap();
        ledger.free_chain(&blocks).unwrap();
        ledger.check_integrity().unwrap();
        assert_eq!(ledger.cached_count(), 3);
        assert_eq!(ledger.free_count(), 9);
    }
    table.release(req_a).unwrap();

    // Prompt B shares all 3 full blocks plus 2 new tokens -> hits all 3 blocks (12 tokens).
    let mut prompt_b = prompt_a[..12].to_vec();
    prompt_b.extend_from_slice(&[999, 1000]);
    let m1 = matcher
        .match_pools(&ledgers, &prompt_b, Some("t1"), b"", None)
        .unwrap();
    assert!(m1.hit());
    assert_eq!(m1.num_blocks, 3);
    assert_eq!(m1.num_tokens, 12);
    assert_eq!(m1.blocks[0], vec![BlockId(1), BlockId(2), BlockId(3)]);
    assert_eq!(m1.blocks[1], vec![BlockId(1), BlockId(2), BlockId(3)]);

    // Touch shared blocks for req_b -> cached_count drops to 0 while referenced.
    let req_b = ReqKey::new(1, 1);
    table.acquire(req_b).unwrap();
    for (g, ledger) in ledgers.iter_mut().enumerate() {
        for &bid in &m1.blocks[g] {
            ledger.touch(bid).unwrap();
        }
        table.append(req_b, g, &m1.blocks[g]).unwrap();
        assert_eq!(ledger.cached_count(), 0);
        assert_eq!(ledger.free_count(), 6);
        ledger.check_integrity().unwrap();
    }
}
