//! Self-reorganizing rewrite equality gate: physically re-laying out the
//! checkpoint must be invisible to the model — identical teacher-forcing
//! predictions before and after `apply_layout`.

use peregrine_model::{testkit, Model};

#[test]
fn apply_layout_is_bit_identical() -> Result<(), peregrine_core::Error> {
    let dir = std::env::temp_dir().join(format!("peregrine_apply_{}", std::process::id()));
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    testkit::build_tiny_model(&dir)?;
    let toks = [3i32, 7, 1, 4, 9, 2];

    // Reference predictions on the original layout.
    let want = {
        let mut m = Model::load(&dir)?;
        m.teacher_forcing(&toks)?
    };

    // Physically rewrite with a deliberately reversed expert order per layer.
    let n_experts = 4i32;
    let n_layers = 2usize;
    let ordered: Vec<Vec<i32>> = (0..n_layers)
        .map(|_| (0..n_experts).rev().collect())
        .collect();
    peregrine_tools::apply_layout(&dir, &ordered)?;

    // Same predictions from the re-laid checkpoint.
    let got = {
        let mut m = Model::load(&dir)?;
        m.teacher_forcing(&toks)?
    };
    assert_eq!(
        got, want,
        "physical re-layout must not change any prediction"
    );

    // The rewrite really moved the expert tensors: layer-1 expert 3 now
    // precedes expert 0 in the file (offset order matches the schedule).
    let st = peregrine_core::SafeTensors::open(&dir)?;
    let off = |name: &str| st.find(name).map(|t| t.off).unwrap_or(u64::MAX);
    let e3 = off("model.layers.1.mlp.experts.3.gate_proj.weight");
    let e0 = off("model.layers.1.mlp.experts.0.gate_proj.weight");
    assert!(
        e3 < e0,
        "reversed schedule → expert 3 stored before expert 0 ({e3} vs {e0})"
    );
    // Within each expert, regions form the two abutting runs in
    // EXPERT_REGION_ORDER (weights then scales).
    for e in 0..n_experts {
        let prefix = format!("model.layers.1.mlp.experts.{e}.");
        let mut prev_end: Option<u64> = None;
        for suffix in peregrine_tools::stwrite::EXPERT_REGION_ORDER {
            let t = st
                .find(&format!("{prefix}{suffix}"))
                .ok_or_else(|| peregrine_core::Error::Format(format!("{prefix}{suffix} missing")))?;
            if let Some(end) = prev_end {
                assert_eq!(
                    t.off, end,
                    "{prefix}{suffix}: must abut previous region in EXPERT_REGION_ORDER"
                );
            }
            prev_end = Some(t.off + t.nbytes as u64);
        }
    }

    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn apply_layout_with_zstd_compresses_experts_and_stays_bit_identical(
) -> Result<(), peregrine_core::Error> {
    // The `--compress zstd` arm of the rewrite: expert payloads re-encode
    // while they pass through memory, the reader decompresses transparently,
    // and predictions must not move. Non-expert tensors keep their scheme.
    let dir = std::env::temp_dir().join(format!("peregrine_apply_zstd_{}", std::process::id()));
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    peregrine_model::testkit::build_tiny_model(&dir)?;
    let toks = [3i32, 7, 1, 4, 9, 2];
    let want = {
        let mut m = Model::load(&dir)?;
        m.teacher_forcing(&toks)?
    };

    let ordered: Vec<Vec<i32>> = (0..2usize).map(|_| (0..4i32).collect()).collect();
    peregrine_tools::apply_layout_with(&dir, &ordered, Some(peregrine_core::Compression::Zstd))?;

    let st = peregrine_core::SafeTensors::open(&dir)?;
    let expert = "model.layers.1.mlp.experts.0.gate_proj.weight";
    let t = st
        .find(expert)
        .ok_or_else(|| peregrine_core::Error::Format(format!("{expert} missing after rewrite")))?;
    assert_eq!(
        t.compression,
        peregrine_core::Compression::Zstd,
        "expert tensor carries the zstd compression tag"
    );
    assert_ne!(
        st.find("model.embed_tokens.weight").map(|t| t.compression),
        Some(peregrine_core::Compression::Zstd),
        "non-expert tensors keep their scheme"
    );

    let got = {
        let mut m = Model::load(&dir)?;
        m.teacher_forcing(&toks)?
    };
    assert_eq!(
        got, want,
        "zstd-compressed rewrite must not change any prediction"
    );
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

/// Minimal config the kblock dims derivation can read (logical expert dims
/// come from here, never from the packed header shape).
fn kblock_fixture_config() -> serde_json::Value {
    serde_json::json!({
        "hidden_size": 256, "num_hidden_layers": 2, "num_attention_heads": 8,
        "n_routed_experts": 2, "num_experts_per_tok": 2, "moe_intermediate_size": 128,
        "intermediate_size": 256, "first_k_dense_replace": 0, "n_shared_experts": 0,
        "vocab_size": 256, "q_lora_rank": 64, "kv_lora_rank": 32,
        "qk_nope_head_dim": 24, "qk_rope_head_dim": 8, "v_head_dim": 32,
        "n_group": 1, "topk_group": 1, "norm_topk_prob": true,
        "routed_scaling_factor": 2.5, "rms_norm_eps": 1e-5, "eos_token_id": [1],
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}
    })
}

#[test]
fn kblock_rewrite_tiles_grouped_experts_and_reads_back_identical() -> Result<(), peregrine_core::Error> {
    use peregrine_core::pack::{write_safetensors, Blob};

    let dir = std::env::temp_dir().join(format!("peregrine_apply_kblock_{}", std::process::id()));
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    std::fs::create_dir_all(&dir)?;
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&kblock_fixture_config())?,
    )?;
    // One grouped-int4 expert: gate_proj logical [o=128, i=256], gs=16 →
    // 16 groups/row, payload 128*16*8 bytes, scales 128*16 f32.
    let (o, ng, gsb) = (128usize, 16usize, 8usize);
    let payload: Vec<u8> = (0..o * ng * gsb).map(|k| ((k * 7) % 251) as u8).collect();
    let scales: Vec<u8> = (0..o * ng).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let name = "model.layers.0.mlp.experts.0.gate_proj.weight";
    let blobs = vec![
        Blob::new(name.to_string(), "U8", vec![o as i64, (o * ng * gsb) as i64 / o as i64], payload.clone()),
        Blob::new(format!("{name}.qs"), "F32", vec![(o * ng) as i64], scales),
    ];
    write_safetensors(&dir, &blobs)?;
    drop(blobs);

    let ordered = vec![vec![0i32]];
    peregrine_tools::apply_layout_with_opts(&dir, &ordered, None, true)?;

    let st = peregrine_core::SafeTensors::open(&dir)?;
    let t = st
        .find(name)
        .ok_or_else(|| peregrine_core::Error::Format(format!("{name} missing after rewrite")))?;
    assert_eq!(
        t.layout,
        Some(("kblock".to_string(), gsb)),
        "grouped expert must carry the kblock layout tag at the detected group width"
    );
    let mut back = vec![0u8; payload.len()];
    st.read_raw(name, &mut back)?;
    assert_eq!(back, payload, "loader must invert the kblock permutation exactly");

    // Combined kblock + zstd streaming rewrite must also preserve bytes and tags.
    peregrine_tools::apply_layout_with_opts(
        &dir,
        &ordered,
        Some(peregrine_core::Compression::Zstd),
        true,
    )?;
    let st_kz = peregrine_core::SafeTensors::open(&dir)?;
    let t_kz = st_kz
        .find(name)
        .ok_or_else(|| peregrine_core::Error::Format(format!("{name} missing after kblock+zstd")))?;
    assert_eq!(t_kz.layout, Some(("kblock".to_string(), gsb)));
    assert_eq!(t_kz.compression, peregrine_core::Compression::Zstd);
    let mut back_kz = vec![0u8; payload.len()];
    st_kz.read_raw(name, &mut back_kz)?;
    assert_eq!(back_kz, payload, "kblock+zstd must round-trip verbatim");
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn kblock_rewrite_refuses_when_nothing_is_grouped() -> Result<(), peregrine_core::Error> {
    use peregrine_core::pack::{write_safetensors, Blob};

    let dir = std::env::temp_dir().join(format!("peregrine_apply_kblock_none_{}", std::process::id()));
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    std::fs::create_dir_all(&dir)?;
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&kblock_fixture_config())?,
    )?;
    // Per-row int4: payload o*(i/2) bytes, one scale per row — detection
    // yields Int4 (not grouped), so there is nothing to tile.
    let (o, i) = (128usize, 256usize);
    let payload = vec![0x11u8; o * (i / 2)];
    let scales: Vec<u8> = (0..o).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let name = "model.layers.0.mlp.experts.0.gate_proj.weight";
    let blobs = vec![
        Blob::new(name.to_string(), "U8", vec![o as i64, (i / 2) as i64], payload),
        Blob::new(format!("{name}.qs"), "F32", vec![o as i64], scales),
    ];
    write_safetensors(&dir, &blobs)?;
    drop(blobs);

    let ordered = vec![vec![0i32]];
    let err = peregrine_tools::apply_layout_with_opts(&dir, &ordered, None, true)
        .err()
        .ok_or_else(|| peregrine_core::Error::Format("per-row container must be refused".into()))?;
    assert!(
        format!("{err}").contains("no grouped-int4/int2-g64"),
        "refusal must name the cause: {err}"
    );
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}
