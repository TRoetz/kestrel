const std = @import("std");
const gguf = @import("gguf.zig");

pub const hidden = 2048;
pub const vocab = 248_320;
pub const context_limit = 1_048_576;
pub const layers = 40;
pub const mtp_layers = 1;
pub const qsa_layers = 10;
pub const gdn_layers = 30;
pub const streams = 4;
pub const rank = 256;
pub const residual = streams * hidden;

pub const q_heads = 16;
pub const kv_heads = 2;
pub const head_dim = 256;
pub const q_per_kv = q_heads / kv_heads;
pub const rope_dim = 64;
pub const rope_base: f32 = 10_000_000;
pub const epsilon: f32 = 1e-6;
pub const index_heads = 4;
pub const index_dim = 128;
pub const pool = 4;
pub const selected_blocks = 512;

pub const gdn_qk_heads = 16;
pub const gdn_v_heads = 32;
pub const state_dim = 128;
pub const value = gdn_v_heads * state_dim;
pub const conv_width = 2 * gdn_qk_heads * state_dim + value;
pub const conv_kernel = 4;

pub const experts = 256;
pub const routed = 8;
pub const feed_forward = 512;
pub const ple_layer = 1;
pub const ple_order = 3;
pub const ple_heads_per_order = 8;
pub const ple_heads = (ple_order - 1) * ple_heads_per_order;
pub const ple_dim = hidden / ple_heads;
pub const ple_rows = 160_003_584;
pub const ple_eos = 248_044;
pub const vram_bytes = 9_800 * 1024 * 1024;
pub const prefill_chunk = 1024;
pub const macro_prefill_max = 10240;

pub fn isQsa(layer: usize) bool {
    return layer == layers or layer % 4 == 3;
}

pub fn validateTrunk(file: *const gguf.GgufFile) !void {
    const matchers = .{
        .{ "block_count", layers + mtp_layers },
        .{ "context_length", context_limit },
        .{ "embedding_length", hidden },
        .{ "attention.head_count", q_heads },
        .{ "attention.head_count_kv", kv_heads },
        .{ "attention.key_length", head_dim },
        .{ "attention.value_length", head_dim },
        .{ "attention.indexer.head_count", index_heads },
        .{ "attention.indexer.key_length", index_dim },
        .{ "attention.indexer.top_k", pool * selected_blocks },
        .{ "rope.dimension_count", rope_dim },
        .{ "ssm.state_size", state_dim },
        .{ "ssm.group_count", gdn_qk_heads },
        .{ "ssm.time_step_rank", gdn_v_heads },
        .{ "ssm.conv_kernel", conv_kernel },
        .{ "ssm.inner_size", value },
        .{ "expert_count", experts },
        .{ "expert_used_count", routed },
        .{ "expert_feed_forward_length", feed_forward },
        .{ "expert_shared_feed_forward_length", feed_forward },
        .{ "hyper_connection.count", streams },
        .{ "hyper_connection.low_rank", rank },
        .{ "nextn_predict_layers", mtp_layers },
        .{ "ple.ngram_size", ple_order },
        .{ "ple.heads_per_ngram", ple_heads_per_order },
        .{ "ple.conv_kernel", conv_kernel },
        .{ "ple.eos_token_id", ple_eos },
        .{ "embedding_length_per_layer_input", ple_dim },
    };
    if (!std.mem.eql(u8, file.getStr("general.architecture") orelse "", "qwen4exp") or
        !std.mem.eql(u8, file.getStr("tokenizer.ggml.pre") orelse "", "qwen4"))
        return error.WrongArchitecture;
    inline for (matchers) |entry| {
        if (file.getU32("qwen4exp." ++ entry[0]) != entry[1]) return error.WrongGeometry;
    }
    const tokens = file.kvs.get("tokenizer.ggml.tokens") orelse return error.WrongGeometry;
    if (tokens != .array_raw or tokens.array_raw.elem_type != 8 or tokens.array_raw.count != vocab)
        return error.WrongGeometry;
    var recurrence: [layers + mtp_layers]bool = undefined;
    if (try file.readBoolArray("qwen4exp.attention.recurrent_layers", &recurrence) != recurrence.len) return error.WrongGeometry;
    var compression: [layers + mtp_layers]u32 = undefined;
    try file.readUIntArray(u32, "qwen4exp.attention.compress_ratios", &compression);
    for (recurrence, compression, 0..) |gdn, ratio, layer| {
        if (gdn == isQsa(layer) or ratio != (if (gdn) @as(u32, 0) else pool)) return error.WrongGeometry;
    }
    var ple_layers: [1]u32 = undefined;
    try file.readUIntArray(u32, "qwen4exp.ple.layers", &ple_layers);
    if (ple_layers[0] != ple_layer) return error.WrongGeometry;
}
