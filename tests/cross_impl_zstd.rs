//! Cross-implementation tests: our pure-Rust zstd vs the C-backed `zstd` crate.

use std::io::{Cursor, Read};

fn gen_text(size: usize) -> Vec<u8> {
    let phrases: &[&[u8]] = &[
        b"The quick brown fox jumps over the lazy dog. ",
        b"Lorem ipsum dolor sit amet, consectetur adipiscing elit. ",
        b"fn main() { println!(\"hello world\"); }\n",
        b"pub struct Compressor { level: u32, window: Vec<u8> }\n",
    ];
    let mut data = Vec::with_capacity(size);
    for phrase in phrases.iter().cycle() {
        let take = phrase.len().min(size - data.len());
        data.extend_from_slice(&phrase[..take]);
        if data.len() >= size { break; }
    }
    data
}

fn gen_random(seed: u32, size: usize) -> Vec<u8> {
    let mut s = seed;
    (0..size).map(|_| {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        (s >> 16) as u8
    }).collect()
}

// --- C-backed zstd (reference) ---

fn c_zstd_compress(data: &[u8], level: i32) -> Vec<u8> {
    let mut enc = zstd::stream::read::Encoder::new(data, level).unwrap();
    let mut out = Vec::new();
    enc.read_to_end(&mut out).unwrap();
    out
}

fn c_zstd_decompress(data: &[u8]) -> Vec<u8> {
    let mut dec = zstd::stream::read::Decoder::new(data).unwrap();
    let mut out = Vec::new();
    dec.read_to_end(&mut out).unwrap();
    out
}

// --- Our pure-Rust zstd ---

fn our_zstd_compress(data: &[u8], level: i32) -> Vec<u8> {
    let mut out = Vec::new();
    libcramjam::zstd::compress(&mut Cursor::new(data), &mut out, Some(level), Some(data.len())).unwrap();
    out
}

fn our_zstd_decompress(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    libcramjam::zstd::decompress(&mut Cursor::new(data), &mut out).unwrap();
    out
}

// =========================================================================
// Self-roundtrip (our compress → our decompress)
// =========================================================================

#[test]
fn self_roundtrip() {
    for (name, data) in [
        ("empty", vec![]),
        ("one_byte", vec![42]),
        ("text_100", gen_text(100)),
        ("text_10k", gen_text(10_000)),
        ("random_1k", gen_random(0xBEEF, 1000)),
    ] {
        let compressed = our_zstd_compress(&data, 0);
        let decompressed = our_zstd_decompress(&compressed);
        assert_eq!(decompressed, data, "self-roundtrip failed: {name}");
    }
}

// =========================================================================
// Cross: C-zstd compress → our decompress
// =========================================================================

#[test]
fn c_compress_our_decompress() {
    for (name, data) in [
        ("empty", vec![]),
        ("one_byte", vec![42]),
        ("text_100", gen_text(100)),
        ("text_1k", gen_text(1000)),
        ("text_10k", gen_text(10_000)),
        ("text_100k", gen_text(100_000)),
        ("random_1k", gen_random(0xDEAD, 1000)),
        ("random_10k", gen_random(0xCAFE, 10_000)),
        ("repeated", vec![0xAA; 50_000]),
        ("sequential", (0u8..=255).cycle().take(10_000).collect()),
    ] {
        for level in [1, 3, 6, 9] {
            let compressed = c_zstd_compress(&data, level);
            let decompressed = our_zstd_decompress(&compressed);
            assert_eq!(
                decompressed, data,
                "c->ours failed: corpus={name}, level={level}"
            );
        }
    }
}

// =========================================================================
// Cross: our compress → C-zstd decompress
// =========================================================================

#[test]
fn our_compress_c_decompress_binary_literals() {
    // Synthesize a corpus with > 128 distinct byte values in the literal pool
    // — this exercises the FSE-compressed Huffman weights path that direct
    // (4-bit packed) encoding can't handle.
    let mut data = Vec::new();
    for i in 0..200_000u32 {
        data.push(((i.wrapping_mul(2654435761) >> 8) & 0xFF) as u8);
    }
    let compressed = our_zstd_compress(&data, 1);
    let decompressed = c_zstd_decompress(&compressed);
    assert_eq!(decompressed, data, "binary corpus c-decode failed");
}

#[test]
fn our_compress_our_decompress_binary_literals() {
    // Same data as above but round-tripped through OUR decoder.  Catches
    // bugs in our decoder's FSE-compressed Huffman weight reader.
    let mut data = Vec::new();
    for i in 0..200_000u32 {
        data.push(((i.wrapping_mul(2654435761) >> 8) & 0xFF) as u8);
    }
    let compressed = our_zstd_compress(&data, 1);
    let decompressed = our_zstd_decompress(&compressed);
    assert_eq!(decompressed, data, "binary corpus our-decode failed");
}

fn read_src_dir() -> Vec<u8> {
    fn read_dir_files(dir: std::path::PathBuf) -> Vec<u8> {
        let mut all = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                all.extend(std::fs::read(entry.path()).unwrap());
            } else if entry.file_type().unwrap().is_dir() {
                all.extend(read_dir_files(entry.path()));
            }
        }
        all
    }
    use std::str::FromStr;
    let mut bytes = read_dir_files(std::path::PathBuf::from_str("./src").unwrap());
    while bytes.len() < 5_000_000 {
        bytes.extend(bytes.clone());
    }
    bytes
}

#[test]
fn our_roundtrip_src_dir() {
    let bytes = read_src_dir();
    let compressed = our_zstd_compress(&bytes, 1);
    let decompressed = our_zstd_decompress(&compressed);
    assert_eq!(decompressed.len(), bytes.len(), "size mismatch");
    assert_eq!(decompressed, bytes, "src corpus our-decode failed");
}

#[test]
fn our_compress_c_decompress_src_dir() {
    // Same data through C decoder — if this passes but our_roundtrip_src_dir
    // fails, the bug is in OUR decoder not the encoder.
    let bytes = read_src_dir();
    let compressed = our_zstd_compress(&bytes, 1);
    let decompressed = c_zstd_decompress(&compressed);
    assert_eq!(decompressed.len(), bytes.len(), "size mismatch");
    assert_eq!(decompressed, bytes, "src corpus c-decode failed");
}

#[test]
fn our_compress_c_decompress_single_file() {
    // Read just one source file to find a smaller failing case.
    let bytes = std::fs::read("./src/zstd_impl/encode.rs").unwrap();
    let compressed = our_zstd_compress(&bytes, 1);
    let decompressed = c_zstd_decompress(&compressed);
    assert_eq!(decompressed, bytes, "single file c-decode failed");
}

#[test]
fn our_compress_our_decompress_single_file() {
    let bytes = std::fs::read("./src/zstd_impl/encode.rs").unwrap();
    let compressed = our_zstd_compress(&bytes, 1);
    let decompressed = our_zstd_decompress(&compressed);
    assert_eq!(decompressed, bytes, "single file ours-decode failed");
}

#[test]
fn our_compress_c_decompress() {
    for (name, data) in [
        ("empty", vec![]),
        ("one_byte", vec![42]),
        ("text_100", gen_text(100)),
        ("text_10k", gen_text(10_000)),
        ("text_100k", gen_text(100_000)),
        ("text_130k", gen_text(130_000)), // crosses 128KB block boundary
        ("text_300k", gen_text(300_000)),
        ("text_1m", gen_text(1_000_000)),
        ("random_1k", gen_random(0xBEEF, 1000)),
        ("random_100k", gen_random(0xBEEF, 100_000)),
        ("repeated_500k", vec![0xAAu8; 500_000]),
    ] {
        for level in [1, 3, 6, 9] {
            let compressed = our_zstd_compress(&data, level);
            let decompressed = c_zstd_decompress(&compressed);
            assert_eq!(
                decompressed, data,
                "ours->c failed: corpus={name}, level={level}"
            );
        }
    }
}

#[test]
fn our_roundtrip_large() {
    // Round-trip large inputs through our encoder + decoder.
    for (name, data) in [
        ("text_1m", gen_text(1_000_000)),
        ("text_5m", gen_text(5_000_000)),
        ("repeated_2m", vec![0xAAu8; 2_000_000]),
    ] {
        for level in [1, 3, 6, 9] {
            let compressed = our_zstd_compress(&data, level);
            let decompressed = our_zstd_decompress(&compressed);
            assert_eq!(
                decompressed, data,
                "ours->ours failed: corpus={name}, level={level}"
            );
        }
    }
}

/// Regression: a level-1 input that mixes long incompressible runs with
/// short matches used to make the block-emit loop spin forever.  The
/// level-1 fast parser's skip-ahead can produce a sequence with
/// `lit_len + match_len > MAX_BLOCK_SIZE`, which the block packer would
/// fail to fit in any chunk and re-emit empty blocks indefinitely.
///
/// We synthesize the pathological pattern instead of pulling in a binary
/// fixture: a long stretch of pseudo-random bytes followed by a short
/// repeat that the parser will pick up as a match.
#[test]
fn our_roundtrip_long_literal_run_then_match() {
    let mut data: Vec<u8> = Vec::with_capacity(800_000);
    // 700 KiB of incompressible data — forces a long literal run.
    data.extend_from_slice(&gen_random(0xC0FFEE_42, 700_000));
    // 100 KiB of repeated text — forces a long match (and thus a single
    // sequence with huge lit_len from the preceding random region).
    let phrase = b"the quick brown fox jumps over the lazy dog ";
    while data.len() < 800_000 {
        data.extend_from_slice(phrase);
    }
    data.truncate(800_000);

    for level in [1, 3] {
        let compressed = our_zstd_compress(&data, level);
        let decompressed = our_zstd_decompress(&compressed);
        assert_eq!(
            decompressed, data,
            "ours->ours failed: long-literal-run-then-match level={level}"
        );
    }
}

/// A compressed block whose 4-stream Huffman literals section declares
/// `regen` (< 6) literals. C zstd rejects these (`MIN_LITERALS_FOR_4_STREAMS`);
/// for 1, 2 and 5 literals the 4-way split used to index past the literals
/// buffer and panic.
fn four_stream_literals_frame(regen: u8) -> Vec<u8> {
    // Huffman tree, direct weights: 2 symbols of weight 1.
    let mut lit = vec![0x80, 0x10];
    // Jump table (1-byte streams 1-3) and 4 one-byte streams.
    lit.extend_from_slice(&[1, 0, 1, 0, 1, 0, 0xff, 0xff, 0xff, 0xff]);
    // Compressed literals, size format 1 (4 streams, 10-bit sizes).
    let hdr = 2 | (1 << 2) | ((regen as u32) << 4) | ((lit.len() as u32) << 14);
    let mut body = hdr.to_le_bytes()[..3].to_vec();
    body.extend_from_slice(&lit);
    body.push(0); // no sequences
    // Last block, compressed.
    let bh = 1 | (2 << 1) | ((body.len() as u32) << 3);
    let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0x20, regen];
    frame.extend_from_slice(&bh.to_le_bytes()[..3]);
    frame.extend_from_slice(&body);
    frame
}

#[test]
fn four_stream_literals_too_short_is_an_error() {
    // 1, 2 and 5 used to panic; 0, 3 and 4 were accepted.
    for regen in [1, 2, 5, 0, 3, 4] {
        let frame = four_stream_literals_frame(regen);
        let mut out = Vec::new();
        assert!(
            libcramjam::zstd::decompress(&mut Cursor::new(&frame), &mut out).is_err(),
            "regen={regen}"
        );
        let mut dec = zstd::stream::read::Decoder::new(&frame[..]).unwrap();
        assert!(dec.read_to_end(&mut Vec::new()).is_err(), "C accepted regen={regen}");
    }
}
