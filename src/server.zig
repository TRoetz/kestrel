const std = @import("std");
const Engine = @import("engine.zig").Engine;
const chat = @import("chat.zig");
const generate = @import("generate.zig");
const Io = std.Io;
extern "kernel32" fn Sleep(dwMilliseconds: u32) callconv(.winapi) void;

const default_model = "qwen4-35b-a3b-ud-iq3_s";
var next_call_seq = std.atomic.Value(u64).init(1);
const json_hdr = &.{ std.http.Header{ .name = "content-type", .value = "application/json" }, std.http.Header{ .name = "access-control-allow-origin", .value = "*" } };

const EngineLock = struct {
    state: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    fn tryLock(self: *EngineLock) bool {
        return self.state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null;
    }

    fn lock(self: *EngineLock) void {
        while (!self.tryLock()) {
            Sleep(2);
        }
    }

    fn unlock(self: *EngineLock) void {
        self.state.store(0, .release);
    }
};

var engine_lock: EngineLock = .{};
var active_conns = std.atomic.Value(u32).init(0);

const ConnCtx = struct {
    io: Io,
    alloc: std.mem.Allocator,
    engine: *Engine,
    stream: Io.net.Stream,
};

fn connWorker(ctx: ConnCtx) void {
    _ = active_conns.fetchAdd(1, .monotonic);
    defer _ = active_conns.fetchSub(1, .monotonic);
    defer ctx.stream.close(ctx.io);
    handle(ctx.io, ctx.alloc, ctx.engine, ctx.stream) catch |err| {
        switch (err) {
            error.ClientDisconnected => std.debug.print("[serve] client stopped — aborted\n", .{}),
            error.WriteFailed, error.HttpConnectionClosing, error.BrokenPipe, error.ConnectionResetByPeer, error.EndOfStream => {},
            else => std.debug.print("kestrel connection: {s}\n", .{@errorName(err)}),
        }
    };
}

pub fn serve(io: Io, alloc: std.mem.Allocator, engine: *Engine, port: u16) !void {
    const addr = try Io.net.IpAddress.parse("127.0.0.1", port);
    var server = try addr.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);
    std.debug.print("kestrel agentic server listening at http://127.0.0.1:{d} (ctx {d}, 3-slot subagent KV pool)\n", .{ port, engine.context });
    while (true) {
        const stream = server.accept(io) catch |err| {
            std.debug.print("kestrel accept: {s}\n", .{@errorName(err)});
            continue;
        };
        if (std.Thread.spawn(.{}, connWorker, .{ConnCtx{ .io = io, .alloc = alloc, .engine = engine, .stream = stream }})) |th| {
            th.detach();
        } else |_| {
            connWorker(.{ .io = io, .alloc = alloc, .engine = engine, .stream = stream });
        }
    }
}

const ExtractedContent = struct {
    text: []const u8,
    image_counts: []const usize,
};

fn extractContent(a: std.mem.Allocator, engine: *Engine, val: std.json.Value, all_vis: *std.ArrayList(f32)) !ExtractedContent {
    return switch (val) {
        .string => |s| .{ .text = s, .image_counts = &.{} },
        .null => .{ .text = "", .image_counts = &.{} },
        .array => |arr| blk: {
            var out: std.ArrayList(u8) = .empty;
            var counts: std.ArrayList(usize) = .empty;
            var missing_mmproj = false;
            for (arr.items) |item| {
                if (item != .object) continue;
                const obj = item.object;
                if (obj.get("type")) |tv| {
                    if (tv == .string) {
                        if (std.mem.eql(u8, tv.string, "text")) {
                            if (obj.get("text")) |tx| if (tx == .string) {
                                if (out.items.len > 0) try out.append(a, '\n');
                                try out.appendSlice(a, tx.string);
                            };
                        } else if (std.mem.eql(u8, tv.string, "image_url") or std.mem.eql(u8, tv.string, "input_image")) {
                            var url_opt: ?[]const u8 = null;
                            if (obj.get("image_url")) |iu| {
                                if (iu == .string) url_opt = iu.string else if (iu == .object) {
                                    if (iu.object.get("url")) |uv| if (uv == .string) { url_opt = uv.string; };
                                }
                            }
                            if (engine.vision) |vis| {
                                if (url_opt) |url| {
                                    const enc = try vis.encodeDataUri(a, url);
                                    try all_vis.appendSlice(a, enc.embeds);
                                    try counts.append(a, enc.n_tokens);
                                }
                            } else {
                                missing_mmproj = true;
                            }
                        }
                    }
                }
            }
            if (missing_mmproj) {
                if (out.items.len > 0) try out.append(a, '\n');
                try out.appendSlice(a, "[Note: An image was attached, pass --mmproj <mmproj-F16.gguf> to enable vision.]");
            }
            break :blk .{ .text = try out.toOwnedSlice(a), .image_counts = try counts.toOwnedSlice(a) };
        },
        else => .{ .text = "", .image_counts = &.{} },
    };
}

const ParsedCall = struct {
    id: []const u8,
    name: []const u8,
    arguments: []const u8,
};

const ParsedOutput = struct {
    reasoning: []const u8,
    content: []const u8,
    tool_calls: []const ParsedCall,
};

fn isJsonLiteral(s: []const u8) bool {
    if (s.len == 0) return false;
    if (std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "null")) return true;
    if (s[0] == '{' or s[0] == '[' or s[0] == '"') return true;

    _ = std.fmt.parseFloat(f64, s) catch return false;
    return true;
}

const FuncHeader = struct { name: []const u8, body_start: usize };
const ParamHeader = struct { key: []const u8, val_start: usize };
const XmlTagMatch = struct { start: usize, after_name: usize, end: usize };

fn findXmlTag(buf: []const u8, start_pos: usize, want_close: bool, tag_name: []const u8) ?XmlTagMatch {
    var i = start_pos;
    while (std.mem.indexOfScalarPos(u8, buf, i, '<')) |lt| {
        i = lt + 1;
        var p = lt + 1;
        if (want_close) {
            if (p >= buf.len or buf[p] != '/') continue;
            p += 1;
        } else {
            if (p < buf.len and buf[p] == '/') continue;
        }
        while (p < buf.len and (buf[p] == ' ' or buf[p] == '\t')) : (p += 1) {}

        if (p < buf.len and buf[p] == '|') {
            p += 1;
            const bar2 = std.mem.indexOfScalarPos(u8, buf, p, '|') orelse continue;
            if (bar2 - p > 24) continue;
            p = bar2 + 1;
            while (p < buf.len and (buf[p] == ' ' or buf[p] == '\t')) : (p += 1) {}
        }
        if (p + tag_name.len > buf.len) continue;
        if (!std.mem.eql(u8, buf[p..][0..tag_name.len], tag_name)) continue;
        const after = p + tag_name.len;
        if (after < buf.len and buf[after] != '>' and buf[after] != '=' and buf[after] != ' ' and buf[after] != '\t' and buf[after] != '\r' and buf[after] != '\n') continue;
        const gt = std.mem.indexOfScalarPos(u8, buf, after, '>') orelse return null;
        return .{ .start = lt, .after_name = after, .end = gt + 1 };
    }
    return null;
}

fn findAnyCloseTag(buf: []const u8, pos: usize) ?XmlTagMatch {
    const names = [_][]const u8{ "function", "tool_call", "invoke", "function_calls" };
    var best: ?XmlTagMatch = null;
    for (names) |nm| {
        if (findXmlTag(buf, pos, true, nm)) |m| {
            if (best == null or m.start < best.?.start) best = m;
        }
    }
    return best;
}

fn findFuncHeader(buf: []const u8) ?FuncHeader {
    const f1 = findXmlTag(buf, 0, false, "function");
    const f2 = findXmlTag(buf, 0, false, "invoke");
    const use_f1 = if (f1) |a| (if (f2) |b| a.start <= b.start else true) else false;
    if (use_f1) {
        const m = f1.?;
        const tag = buf[m.after_name .. m.end - 1];
        const eq_p = std.mem.indexOfScalar(u8, tag, '=') orelse return null;
        const name = std.mem.trim(u8, tag[eq_p + 1 ..], " \r\n\t\"'");
        if (name.len == 0) return null;
        return .{ .name = name, .body_start = m.end };
    } else if (f2) |m| {
        const tag = buf[m.after_name .. m.end - 1];
        const npos = std.mem.indexOf(u8, tag, "name=") orelse return null;
        const raw_name = std.mem.trim(u8, tag[npos + "name=".len ..], " \r\n\t\"'");
        if (raw_name.len == 0) return null;
        return .{ .name = raw_name, .body_start = m.end };
    }
    return null;
}

fn findParamHeader(buf: []const u8, pos: usize) ?ParamHeader {
    const m = findXmlTag(buf, pos, false, "parameter") orelse return null;
    const tag = buf[m.after_name .. m.end - 1];
    if (tag.len > 0 and tag[0] == '=') {
        const key = std.mem.trim(u8, tag[1..], " \r\n\t\"'");
        return .{ .key = key, .val_start = m.end };
    }
    const npos = std.mem.indexOf(u8, tag, "name=") orelse return null;
    const key = std.mem.trim(u8, tag[npos + "name=".len ..], " \r\n\t\"'");
    return .{ .key = key, .val_start = m.end };
}

fn parseOneToolCall(a: std.mem.Allocator, raw_inner: []const u8, idx: usize) !?ParsedCall {
    const inner = std.mem.trim(u8, raw_inner, " \r\n\t");
    if (inner.len == 0) return null;
    const call_id = try std.fmt.allocPrint(a, "call_kestrel_{d}_{d}", .{ next_call_seq.fetchAdd(1, .monotonic), idx });

    if (findFuncHeader(inner)) |fh| {
        var args_buf: std.ArrayList(u8) = .empty;
        try args_buf.append(a, '{');
        var pos = fh.body_start;
        var first = true;
        while (findParamHeader(inner, pos)) |ph| {
            const pclose = findXmlTag(inner, ph.val_start, true, "parameter") orelse break;
            const vend = pclose.start;
            const val_raw = std.mem.trim(u8, inner[ph.val_start..vend], "\r\n");
            if (!first) try args_buf.append(a, ',');
            first = false;
            const kjson = try std.json.Stringify.valueAlloc(a, ph.key, .{});
            try args_buf.appendSlice(a, kjson);
            try args_buf.append(a, ':');
            if (isJsonLiteral(val_raw)) {

                if (std.json.parseFromSlice(std.json.Value, a, val_raw, .{})) |_| {
                    try args_buf.appendSlice(a, val_raw);
                } else |_| {
                    const vjson = try std.json.Stringify.valueAlloc(a, val_raw, .{});
                    try args_buf.appendSlice(a, vjson);
                }
            } else {
                const vjson = try std.json.Stringify.valueAlloc(a, val_raw, .{});
                try args_buf.appendSlice(a, vjson);
            }
            pos = pclose.end;
        }
        try args_buf.append(a, '}');
        return .{ .id = call_id, .name = fh.name, .arguments = try args_buf.toOwnedSlice(a) };
    }

    const parsed = std.json.parseFromSlice(std.json.Value, a, inner, .{}) catch return null;
    if (parsed.value != .object) return null;
    const obj = parsed.value.object;
    const nv = obj.get("name") orelse return null;
    if (nv != .string) return null;
    const args_str = if (obj.get("arguments")) |av| switch (av) {
        .string => |s| s,
        else => try std.json.Stringify.valueAlloc(a, av, .{}),
    } else "{}";
    return .{ .id = call_id, .name = nv.string, .arguments = args_str };
}

fn parseModelOutput(a: std.mem.Allocator, raw: []const u8, had_thinking: bool) !ParsedOutput {
    var reasoning: []const u8 = "";
    var rest = raw;

    if (std.mem.indexOf(u8, rest, "</think>")) |end_t| {
        const start_t = if (std.mem.indexOf(u8, rest[0..end_t], "<think>")) |st| st + "<think>".len else 0;
        reasoning = std.mem.trim(u8, rest[start_t..end_t], " \r\n\t");
        rest = rest[end_t + "</think>".len ..];
    } else if (had_thinking) {

        if (std.mem.indexOf(u8, rest, "<tool_call>")) |tc_pos| {
            const start_t = if (std.mem.indexOf(u8, rest[0..tc_pos], "<think>")) |st| st + "<think>".len else 0;
            reasoning = std.mem.trim(u8, rest[start_t..tc_pos], " \r\n\t");
            rest = rest[tc_pos..];
        } else {
            reasoning = std.mem.trim(u8, rest, " \r\n\t");
            rest = "";
        }
    }

    var calls: std.ArrayList(ParsedCall) = .empty;
    var visible: std.ArrayList(u8) = .empty;
    var pos: usize = 0;
    while (true) {
        const m_tc = findXmlTag(rest, pos, false, "tool_call");
        const m_fc = findXmlTag(rest, pos, false, "function_calls");
        const m_inv = findXmlTag(rest, pos, false, "invoke");
        var first_open: ?XmlTagMatch = m_tc;
        var kind: u8 = 0;
        if (m_fc) |mf| {
            if (first_open == null or mf.start < first_open.?.start) { first_open = mf; kind = 1; }
        }
        if (m_inv) |mi| {
            if (first_open == null or mi.start < first_open.?.start) { first_open = mi; kind = 2; }
        }
        const open = first_open orelse break;
        try visible.appendSlice(a, rest[pos..open.start]);
        if (kind == 1) {

            pos = open.end;
            continue;
        }
        if (kind == 0) {
            const close = findXmlTag(rest, open.end, true, "tool_call");
            const te = if (close) |c| c.start else rest.len;
            if (try parseOneToolCall(a, rest[open.end..te], calls.items.len)) |tc| {
                try calls.append(a, tc);
            }
            pos = if (close) |c| c.end else rest.len;
        } else {
            const close = findXmlTag(rest, open.end, true, "invoke");
            const te = if (close) |c| c.start else rest.len;
            if (try parseOneToolCall(a, rest[open.start..te], calls.items.len)) |tc| {
                try calls.append(a, tc);
            }
            pos = if (close) |c| c.end else rest.len;
            if (findXmlTag(rest, pos, true, "function_calls")) |fc_close| {
                if (std.mem.trim(u8, rest[pos..fc_close.start], " \r\n\t").len == 0) pos = fc_close.end;
            }
        }
    }
    try visible.appendSlice(a, rest[pos..]);
    return .{
        .reasoning = reasoning,
        .content = std.mem.trim(u8, try visible.toOwnedSlice(a), " \r\n\t"),
        .tool_calls = try calls.toOwnedSlice(a),
    };
}

const LiveStreamer = struct {
    io: Io,
    engine: *Engine,
    base_hits: u64,
    base_misses: u64,
    start_ts: Io.Timestamp,
    alloc: std.mem.Allocator,
    writer: *std.Io.Writer,
    socket_writer: *std.Io.Writer,
    id: []const u8,
    created: i128,
    model: []const u8,
    in_think: bool,
    in_tool: bool = false,
    sent_role: bool = false,
    emitted_tools: usize = 0,
    tok_count: usize = 0,
    tool_buf: std.ArrayList(u8) = .empty,
    utf8_buf: std.ArrayList(u8) = .empty,
    tag_buf: std.ArrayList(u8) = .empty,
    tool_started: bool = false,
    tool_cursor: usize = 0,
    tool_params: usize = 0,
    tool_tok_ticks: usize = 0,
    first_tool_id: ?[]const u8 = null,

    fn onPiece(ctx: *anyopaque, piece: []const u8) anyerror!void {
        const self: *LiveStreamer = @ptrCast(@alignCast(ctx));
        if (piece.len == 0) return;
        self.tok_count += 1;
        if (self.tok_count == 1) {
            self.start_ts = Io.Clock.awake.now(self.io);
            std.debug.print("[decode] first token: {s} (think={} tool={})\n", .{ piece, self.in_think, self.in_tool });
        } else if (self.tok_count % 64 == 0) {
            const dt = generate.seconds(self.io, self.start_ts);
            const st = self.engine.stats();
            const dh = st.hits - self.base_hits;
            const dm = st.misses - self.base_misses;
            const hr = if (dh + dm > 0) @as(f64, @floatFromInt(dh)) * 100.0 / @as(f64, @floatFromInt(dh + dm)) else 0.0;
            const tps = if (dt > 0) @as(f64, @floatFromInt(self.tok_count)) / dt else 0.0;
            std.debug.print("[decode] {d} tok ({d:.1} tok/s) hits={d:.1}% think={} tool={} | {s}\n", .{
                self.tok_count, tps, hr, self.in_think, self.in_tool, piece,
            });
            if (self.engine.profile_detail and self.tok_count % 256 == 0) {
                self.engine.printDecodeProfile();
            }
        }
        if (std.mem.eql(u8, piece, "<think>")) {
            self.in_think = true;
            return;
        }
        if (std.mem.eql(u8, piece, "</think>")) {
            self.utf8_buf.clearRetainingCapacity();
            self.in_think = false;
            return;
        }
        if (std.mem.eql(u8, piece, "<tool_call>")) {
            try self.flushTagBuf();
            self.startToolCapture();
            return;
        }
        if (std.mem.eql(u8, piece, "</tool_call>")) {
            if (self.in_tool) {
                try self.finishToolCapture();
            }
            return;
        }
        if (self.in_tool) {
            try self.tool_buf.appendSlice(self.alloc, piece);
            try self.pumpToolStream();
            self.tool_tok_ticks += 1;
            if ((self.tool_tok_ticks & 31) == 0) {
                self.writer.writeAll(": \n\n") catch return error.ClientDisconnected;
                self.writer.flush() catch return error.ClientDisconnected;
                self.socket_writer.flush() catch return error.ClientDisconnected;
            }
            if (findAnyCloseTag(self.tool_buf.items, 0) != null) {
                try self.finishToolCapture();
            }
            return;
        }
        if (self.in_think) {
            try self.emitText(piece);
            return;
        }

        if (self.tag_buf.items.len > 0 or std.mem.indexOfScalar(u8, piece, '<') != null) {
            var rem = piece;
            if (self.tag_buf.items.len == 0) {
                if (std.mem.indexOfScalar(u8, rem, '<')) |lt| {
                    if (lt > 0) try self.emitText(rem[0..lt]);
                    rem = rem[lt..];
                }
            }
            try self.tag_buf.appendSlice(self.alloc, rem);
            const tb = self.tag_buf.items;

            if (findXmlTag(tb, 0, false, "tool_call") orelse findXmlTag(tb, 0, false, "function_calls")) |mt| {
                const rest = try self.alloc.dupe(u8, tb[mt.end..]);
                self.tag_buf.clearRetainingCapacity();
                self.startToolCapture();
                try self.tool_buf.appendSlice(self.alloc, rest);
                try self.pumpToolStream();
                return;
            }
            if (findXmlTag(tb, 0, false, "function") orelse findXmlTag(tb, 0, false, "invoke")) |mt| {
                const rest = try self.alloc.dupe(u8, tb[mt.start..]);
                self.tag_buf.clearRetainingCapacity();
                self.startToolCapture();
                try self.tool_buf.appendSlice(self.alloc, rest);
                try self.pumpToolStream();
                return;
            }
            if (findXmlTag(tb, 0, true, "tool_call") orelse
                findXmlTag(tb, 0, true, "function") orelse
                findXmlTag(tb, 0, true, "function_calls") orelse
                findXmlTag(tb, 0, true, "invoke") orelse
                findXmlTag(tb, 0, true, "parameter")) |mt|
            {
                const rest = try self.alloc.dupe(u8, tb[mt.end..]);
                self.tag_buf.clearRetainingCapacity();
                if (rest.len > 0) try self.emitText(rest);
                return;
            }

            const has_gt = std.mem.indexOfScalar(u8, tb, '>') != null;
            if (!has_gt and tb.len < 48) {
                const m1 = "<tool_call>";
                const m2 = "<function=";
                const m3 = "</tool_call>";
                const m4 = "<function_calls>";
                const m5 = "<invoke ";
                const m6 = "</function_calls>";
                const m7 = "</function>";
                const m8 = "</invoke>";
                const m9 = "</parameter>";
                const is_ns = (tb.len == 1) or
                    std.mem.startsWith(u8, tb, "<|") or
                    std.mem.startsWith(u8, tb, "< |") or
                    std.mem.startsWith(u8, tb, "</|") or
                    std.mem.startsWith(u8, tb, "</ |") or
                    std.mem.eql(u8, tb, "< ") or
                    std.mem.eql(u8, tb, "</") or
                    std.mem.eql(u8, tb, "</ ");
                const is_prefix = is_ns or
                    (tb.len < m1.len and std.mem.startsWith(u8, m1, tb)) or
                    (tb.len < m2.len and std.mem.startsWith(u8, m2, tb)) or
                    (tb.len < m3.len and std.mem.startsWith(u8, m3, tb)) or
                    (tb.len < m4.len and std.mem.startsWith(u8, m4, tb)) or
                    (tb.len < m5.len and std.mem.startsWith(u8, m5, tb)) or
                    (tb.len < m6.len and std.mem.startsWith(u8, m6, tb)) or
                    (tb.len < m7.len and std.mem.startsWith(u8, m7, tb)) or
                    (tb.len < m8.len and std.mem.startsWith(u8, m8, tb)) or
                    (tb.len < m9.len and std.mem.startsWith(u8, m9, tb));
                if (is_prefix) return;
            }
            try self.flushTagBuf();
            return;
        }
        try self.emitText(piece);
    }

    fn flushTagBuf(self: *LiveStreamer) !void {
        if (self.tag_buf.items.len == 0) return;
        const copy = try self.alloc.dupe(u8, self.tag_buf.items);
        self.tag_buf.clearRetainingCapacity();
        try self.emitText(copy);
    }

    fn startToolCapture(self: *LiveStreamer) void {
        self.in_think = false;
        self.in_tool = true;
        self.tool_started = false;
        self.tool_cursor = 0;
        self.tool_params = 0;
        self.tool_buf.clearRetainingCapacity();
    }

    fn emitToolDelta(self: *LiveStreamer, id_opt: ?[]const u8, name_opt: ?[]const u8, args: []const u8) !void {
        const chunk = if (id_opt) |cid|
            try std.json.Stringify.valueAlloc(self.alloc, .{
                .id = self.id,
                .object = "chat.completion.chunk",
                .created = self.created,
                .model = self.model,
                .choices = .{.{
                    .index = 0,
                    .delta = .{
                        .tool_calls = .{.{
                            .index = self.emitted_tools,
                            .id = cid,
                            .type = "function",
                            .function = .{ .name = name_opt.?, .arguments = args },
                        }},
                    },
                    .finish_reason = null,
                }},
            }, .{})
        else
            try std.json.Stringify.valueAlloc(self.alloc, .{
                .id = self.id,
                .object = "chat.completion.chunk",
                .created = self.created,
                .model = self.model,
                .choices = .{.{
                    .index = 0,
                    .delta = .{
                        .tool_calls = .{.{
                            .index = self.emitted_tools,
                            .function = .{ .arguments = args },
                        }},
                    },
                    .finish_reason = null,
                }},
            }, .{});
        self.writer.print("data: {s}\n\n", .{chunk}) catch return error.ClientDisconnected;
        self.writer.flush() catch return error.ClientDisconnected;
        self.socket_writer.flush() catch return error.ClientDisconnected;
        self.sent_role = true;
    }

    fn pumpToolStream(self: *LiveStreamer) !void {
        const buf = self.tool_buf.items;
        if (!self.tool_started) {
            if (findFuncHeader(buf)) |fh| {
                const call_id = try std.fmt.allocPrint(self.alloc, "call_{s}_{d}", .{ self.id, self.emitted_tools });
                if (self.first_tool_id == null) self.first_tool_id = call_id;
                try self.emitToolDelta(call_id, fh.name, "{");
                self.tool_started = true;
                self.tool_cursor = fh.body_start;
                self.tool_params = 0;
            }
        }
        if (self.tool_started) {
            while (findParamHeader(buf, self.tool_cursor)) |ph| {
                const pclose = findXmlTag(buf, ph.val_start, true, "parameter") orelse break;
                const vend = pclose.start;
                const val_raw = std.mem.trim(u8, buf[ph.val_start..vend], "\r\n");
                var pbuf: std.ArrayList(u8) = .empty;
                if (self.tool_params > 0) try pbuf.append(self.alloc, ',');
                const kjson = try std.json.Stringify.valueAlloc(self.alloc, ph.key, .{});
                try pbuf.appendSlice(self.alloc, kjson);
                try pbuf.append(self.alloc, ':');
                if (isJsonLiteral(val_raw)) {
                    if (std.json.parseFromSlice(std.json.Value, self.alloc, val_raw, .{})) |_| {
                        try pbuf.appendSlice(self.alloc, val_raw);
                    } else |_| {
                        const vjson = try std.json.Stringify.valueAlloc(self.alloc, val_raw, .{});
                        try pbuf.appendSlice(self.alloc, vjson);
                    }
                } else {
                    const vjson = try std.json.Stringify.valueAlloc(self.alloc, val_raw, .{});
                    try pbuf.appendSlice(self.alloc, vjson);
                }
                try self.emitToolDelta(null, null, pbuf.items);
                self.tool_params += 1;
                self.tool_cursor = pclose.end;
            }
        }
    }

    fn finishToolCapture(self: *LiveStreamer) !void {
        try self.pumpToolStream();
        if (self.tool_started) {
            const buf = self.tool_buf.items;
            if (findParamHeader(buf, self.tool_cursor)) |ph| {
                const vend = if (findAnyCloseTag(buf, ph.val_start)) |cm| cm.start else buf.len;
                const val_raw = std.mem.trim(u8, buf[ph.val_start..vend], "\r\n");
                if (ph.key.len > 0 and val_raw.len > 0) {
                    var pbuf: std.ArrayList(u8) = .empty;
                    if (self.tool_params > 0) try pbuf.append(self.alloc, ',');
                    try pbuf.appendSlice(self.alloc, try std.json.Stringify.valueAlloc(self.alloc, ph.key, .{}));
                    try pbuf.append(self.alloc, ':');
                    try pbuf.appendSlice(self.alloc, try std.json.Stringify.valueAlloc(self.alloc, val_raw, .{}));
                    try self.emitToolDelta(null, null, pbuf.items);
                    self.tool_params += 1;
                }
            }
        }
        self.in_tool = false;
        if (self.tool_started) {
            try self.emitToolDelta(null, null, "}");
            self.emitted_tools += 1;
            self.tool_started = false;
            self.tool_buf.clearRetainingCapacity();
        } else {
            try self.emitParsedTool();
        }
    }

    fn emitParsedTool(self: *LiveStreamer) !void {
        if (try parseOneToolCall(self.alloc, self.tool_buf.items, self.emitted_tools)) |tc| {
            if (self.first_tool_id == null) self.first_tool_id = tc.id;
            const chunk = try std.json.Stringify.valueAlloc(self.alloc, .{
                .id = self.id,
                .object = "chat.completion.chunk",
                .created = self.created,
                .model = self.model,
                .choices = .{.{
                    .index = 0,
                    .delta = .{
                        .role = "assistant",
                        .tool_calls = .{.{
                            .index = self.emitted_tools,
                            .id = tc.id,
                            .type = "function",
                            .function = .{ .name = tc.name, .arguments = tc.arguments },
                        }},
                    },
                    .finish_reason = null,
                }},
            }, .{});
            try self.writer.print("data: {s}\n\n", .{chunk});
            try self.writer.flush();
            try self.socket_writer.flush();
            self.emitted_tools += 1;
            self.sent_role = true;
        }
        self.tool_buf.clearRetainingCapacity();
    }

    fn checkCancel(ctx: *anyopaque) bool {
        const self: *LiveStreamer = @ptrCast(@alignCast(ctx));
        self.writer.writeAll(": \n\n") catch return true;
        self.writer.flush() catch return true;
        self.socket_writer.flush() catch return true;
        return false;
    }

    fn emitText(self: *LiveStreamer, piece: []const u8) !void {
        if (piece.len == 0) return;
        try self.utf8_buf.appendSlice(self.alloc, piece);
        if (!std.unicode.utf8ValidateSlice(self.utf8_buf.items)) {
            if (self.utf8_buf.items.len < 4) return;
            self.utf8_buf.clearRetainingCapacity();
            return;
        }
        const valid_text = self.utf8_buf.items;
        const chunk = if (self.in_think)
            try std.json.Stringify.valueAlloc(self.alloc, .{
                .id = self.id,
                .object = "chat.completion.chunk",
                .created = self.created,
                .model = self.model,
                .choices = .{.{ .index = 0, .delta = .{ .role = "assistant", .reasoning_content = valid_text }, .finish_reason = null }},
            }, .{})
        else
            try std.json.Stringify.valueAlloc(self.alloc, .{
                .id = self.id,
                .object = "chat.completion.chunk",
                .created = self.created,
                .model = self.model,
                .choices = .{.{ .index = 0, .delta = .{ .role = "assistant", .content = valid_text }, .finish_reason = null }},
            }, .{});
        self.utf8_buf.clearRetainingCapacity();
        self.writer.print("data: {s}\n\n", .{chunk}) catch return error.ClientDisconnected;
        self.writer.flush() catch return error.ClientDisconnected;
        self.socket_writer.flush() catch return error.ClientDisconnected;
        self.sent_role = true;
    }
};

fn jsonFloat(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn jsonUsize(obj: std.json.ObjectMap, key: []const u8) ?usize {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        .float => |f| if (f >= 0) @intFromFloat(f) else null,
        else => null,
    };
}

fn handle(io: Io, alloc: std.mem.Allocator, engine: *Engine, stream: Io.net.Stream) !void {
    var recv: [16384]u8 = undefined;
    var send: [16384]u8 = undefined;
    var reader = stream.reader(io, &recv);
    var writer = stream.writer(io, &send);
    var server = std.http.Server.init(&reader.interface, &writer.interface);
    var req = try server.receiveHead();
    const target = req.head.target;

    if (req.head.method == .OPTIONS) {
        return req.respond("", .{
            .status = .no_content,
            .keep_alive = false,
            .extra_headers = &.{
                .{ .name = "access-control-allow-origin", .value = "*" },
                .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
                .{ .name = "access-control-allow-headers", .value = "*" },
            },
        });
    }
    if (req.head.method == .GET and std.mem.eql(u8, target, "/health")) {
        return req.respond("{\"status\":\"ok\",\"kv_mode\":\"kvq\",\"geometry\":\"q4_lite\"}", .{ .extra_headers = json_hdr, .keep_alive = false });
    }
    if (req.head.method == .GET and std.mem.eql(u8, target, "/v1/models")) {
        return req.respond("{\"object\":\"list\",\"data\":[{\"id\":\"" ++ default_model ++ "\",\"object\":\"model\",\"owned_by\":\"kestrel\"}]}", .{ .extra_headers = json_hdr, .keep_alive = false });
    }
    if (req.head.method != .POST or !std.mem.eql(u8, target, "/v1/chat/completions")) {
        return req.respond("{\"error\":{\"message\":\"Unknown endpoint\"}}", .{ .extra_headers = json_hdr, .keep_alive = false, .status = .not_found });
    }

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var body_buf: [8192]u8 = undefined;
    const r = try req.readerExpectContinue(&body_buf);

    const body = r.allocRemaining(a, .limited(16 * 1024 * 1024)) catch |err| {
        if (err == error.StreamTooLong) return req.respond("{\"error\":{\"message\":\"Request exceeds 16 MiB\"}}", .{ .extra_headers = json_hdr, .keep_alive = false, .status = .payload_too_large });
        return err;
    };

    const parsed_req = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch
        return badRequest(&req, a, "Invalid JSON request body.");
    if (parsed_req.value != .object) return badRequest(&req, a, "Expected JSON object.");
    const root_obj = parsed_req.value.object;

    const req_model = if (root_obj.get("model")) |mv| (if (mv == .string) mv.string else default_model) else default_model;
    const stream_mode = if (root_obj.get("stream")) |sv| (sv == .bool and sv.bool) else false;

    var thinking_explicit = false;
    var effort: []const u8 = "high";
    if (root_obj.get("enable_thinking")) |et| {
        if (et == .bool) {
            effort = if (et.bool) "high" else "off";
            thinking_explicit = true;
        }
    }
    const re_val = root_obj.get("reasoning_effort") orelse blk_ctk: {
        if (root_obj.get("chat_template_kwargs")) |ctk| {
            if (ctk == .object) break :blk_ctk ctk.object.get("reasoning_effort");
        }
        break :blk_ctk null;
    };
    if (re_val) |re| {
        if (re == .string) {
            const e = re.string;
            if (std.mem.eql(u8, e, "none") or std.mem.eql(u8, e, "minimal") or std.mem.eql(u8, e, "off")) {
                effort = "off";
            } else if (std.mem.eql(u8, e, "xhigh")) {
                effort = "xhigh";
            } else if (std.mem.eql(u8, e, "low")) {
                effort = "low";
            } else {

                effort = "high";
            }
            thinking_explicit = true;
        }
    }
    var thinking = !std.mem.eql(u8, effort, "off");

    const msgs_val = root_obj.get("messages") orelse return badRequest(&req, a, "Missing messages array.");
    if (msgs_val != .array) return badRequest(&req, a, "messages must be an array.");

    var sbuf: [16384]u8 = undefined;
    const StreamResp = @TypeOf(req.respondStreaming(&sbuf, .{
        .respond_options = .{ .keep_alive = false },
    }) catch unreachable);
    var stream_resp: ?StreamResp = null;
    if (stream_mode) {
        stream_resp = try req.respondStreaming(&sbuf, .{
            .respond_options = .{
                .extra_headers = &.{
                    .{ .name = "content-type", .value = "text/event-stream" },
                    .{ .name = "cache-control", .value = "no-cache" },
                    .{ .name = "access-control-allow-origin", .value = "*" },
                },
                .keep_alive = false,
            },
        });
        const sr = &(stream_resp.?);
        if (!engine_lock.tryLock()) {
            std.debug.print("[serve] queued concurrent stream (active={d})\n", .{active_conns.load(.monotonic)});
            var waited_ms: u32 = 0;
            while (!engine_lock.tryLock()) {
                if (waited_ms == 0 or waited_ms >= 2000) {
                    try sr.writer.writeAll(": queued\n\n");
                    try sr.writer.flush();
                    try writer.interface.flush();
                    waited_ms = 0;
                }
                Sleep(2);
                waited_ms += 2;
            }
        }
    } else {
        engine_lock.lock();
    }
    defer engine_lock.unlock();
    var msgs: std.ArrayList(chat.Message) = .empty;
    var all_vis: std.ArrayList(f32) = .empty;
    for (msgs_val.array.items) |mv| {
        if (mv != .object) continue;
        const mo = mv.object;
        const role = if (mo.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
        const ext = if (mo.get("content")) |cv| try extractContent(a, engine, cv, &all_vis) else ExtractedContent{ .text = "", .image_counts = &.{} };
        const content = ext.text;
        const reasoning_c = if (mo.get("reasoning_content")) |rc| (if (rc == .string) rc.string else null) else null;
        const tc_id = if (mo.get("tool_call_id")) |idv| (if (idv == .string) idv.string else null) else null;

        var tcs: std.ArrayList(chat.ToolCall) = .empty;
        if (mo.get("tool_calls")) |tcv| {
            if (tcv == .array) {
                for (tcv.array.items) |item| {
                    if (item != .object) continue;
                    const fn_v = item.object.get("function") orelse continue;
                    if (fn_v != .object) continue;
                    const fn_name = if (fn_v.object.get("name")) |nv| (if (nv == .string) nv.string else continue) else continue;
                    const fn_args = if (fn_v.object.get("arguments")) |av| switch (av) {
                        .string => |s| s,
                        else => try std.json.Stringify.valueAlloc(a, av, .{}),
                    } else "{}";
                    const id_s = if (item.object.get("id")) |iv| (if (iv == .string) iv.string else "") else "";
                    try tcs.append(a, .{ .id = id_s, .name = fn_name, .arguments = fn_args });
                }
            }
        }
        const owned_tcs = try tcs.toOwnedSlice(a);
        var exact_toks: ?[]const u32 = null;
        var exact_think: bool = true;
        if (std.mem.eql(u8, role, "assistant") and owned_tcs.len > 0) {
            if (engine.lookupAssistantTurn(owned_tcs[0].id)) |hit| {
                exact_toks = hit.tokens;
                exact_think = hit.had_thinking;
            }
        }
        try msgs.append(a, .{
            .role = role,
            .content = content,
            .reasoning_content = reasoning_c,
            .tool_calls = owned_tcs,
            .tool_call_id = tc_id,
            .image_token_counts = ext.image_counts,
            .exact_tokens = exact_toks,
            .exact_had_thinking = exact_think,
        });
    }

    var tools_str: ?[]const u8 = null;
    if (root_obj.get("tools")) |tv| {
        if (tv == .array and tv.array.items.len > 0) {
            tools_str = try std.json.Stringify.valueAlloc(a, tv, .{});
        }
    }

    if (!thinking_explicit and tools_str == null and msgs.items.len <= 2) {
        var total_chars: usize = 0;
        for (msgs.items) |m| total_chars += m.content.len;
        if (total_chars < 1200) {
            thinking = false;
            effort = "off";
        }
    }

    var sample_cfg: generate.SampleConfig = if (thinking)
        .{ .temperature = 0.6, .think_temperature = 0.9, .top_p = 0.95, .min_p = 0.0, .top_k = 20, .presence_penalty = 0.5, .think_budget = engine.sampling.think_budget, .start_in_think = true }
    else
        .{ .temperature = 0.7, .top_p = 0.80, .min_p = 0.0, .top_k = 20, .presence_penalty = 1.5 };

    const req_think_temp = jsonFloat(root_obj, "think_temperature") orelse jsonFloat(root_obj, "thinking_temperature") orelse blk_tt: {
        if (root_obj.get("chat_template_kwargs")) |ctk| {
            if (ctk == .object) break :blk_tt jsonFloat(ctk.object, "think_temperature") orelse jsonFloat(ctk.object, "thinking_temperature");
        }
        break :blk_tt null;
    };
    if (jsonFloat(root_obj, "temperature")) |v| {
        sample_cfg.temperature = v;
        if (v <= 0.0 and req_think_temp == null) sample_cfg.think_temperature = null;
    }
    if (req_think_temp) |v| sample_cfg.think_temperature = if (v < 0.0) null else v;
    if (jsonFloat(root_obj, "top_p")) |v| sample_cfg.top_p = v;
    if (jsonUsize(root_obj, "top_k")) |v| sample_cfg.top_k = v;
    if (jsonFloat(root_obj, "min_p")) |v| sample_cfg.min_p = v;
    if (jsonFloat(root_obj, "presence_penalty")) |v| sample_cfg.presence_penalty = v;
    const tb_req = jsonUsize(root_obj, "thinking_token_budget") orelse blk_tb: {
        if (root_obj.get("chat_template_kwargs")) |ctk| {
            if (ctk == .object) break :blk_tb jsonUsize(ctk.object, "thinking_token_budget");
        }
        break :blk_tb null;
    };
    if (tb_req) |v| sample_cfg.think_budget = v;

    if (engine.sampling.temp) |v| {
        sample_cfg.temperature = v;
        if (v <= 0.0 and engine.sampling.think_temp == null) sample_cfg.think_temperature = null;
    }
    if (engine.sampling.think_temp) |v| sample_cfg.think_temperature = if (v < 0.0) null else v;
    if (engine.sampling.top_p) |v| sample_cfg.top_p = v;
    if (engine.sampling.top_k) |v| sample_cfg.top_k = v;
    if (engine.sampling.min_p) |v| sample_cfg.min_p = v;
    if (engine.sampling.presence_penalty) |v| sample_cfg.presence_penalty = v;
    if (engine.sampling.think_budget > 0) sample_cfg.think_budget = engine.sampling.think_budget;

    const prompt = chat.promptWithToolsEffort(a, &engine.tokenizer, msgs.items, tools_str, effort) catch |err| {
        if (stream_resp) |*sr| {
            try sr.writer.print("data: {{\"error\":{{\"message\":\"{s}\"}}}}\n\ndata: [DONE]\n\n", .{@errorName(err)});
            return sr.end();
        }
        return badRequest(&req, a, @errorName(err));
    };

    const max_opt = root_obj.get("max_completion_tokens") orelse root_obj.get("max_tokens");
    const client_max: usize = if (max_opt) |mv| (if (mv == .integer and mv.integer > 0) @intCast(mv.integer) else 0) else 0;
    const effort_floor: usize = if (!thinking)
        8192
    else if (std.mem.eql(u8, effort, "xhigh"))
        131072
    else if (std.mem.eql(u8, effort, "high"))
        65536
    else
        32768;

    const requested_max: usize = if (client_max > 0 and client_max < 4096) client_max else @max(client_max, effort_floor);
    if (prompt.len >= engine.context) {
        if (stream_resp) |*sr| {
            try sr.writer.writeAll("data: {\"error\":{\"message\":\"Prompt exceeds configured context window.\"}}\n\ndata: [DONE]\n\n");
            return sr.end();
        }
        return badRequest(&req, a, "Prompt exceeds configured context window.");
    }
    const max = @min(requested_max, engine.context - prompt.len);

    const is_side_req = (prompt.len < 512 and tools_str == null and all_vis.items.len == 0 and engine.tokens.items.len >= 1024);
    var saved_side: ?Engine.SideState = null;
    if (is_side_req) {
        saved_side = try engine.saveSideState(a, prompt.len + @min(max, 512));
    }
    defer if (saved_side) |st| {
        engine.restoreSideState(st) catch {};
        st.deinit(a);
    };

    const vis_hash: u64 = if (all_vis.items.len > 0) std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(all_vis.items)) else 0;
    std.debug.print("[serve] req: {d} msgs, {d} tok, temp={d:.2} (think={d:.2}), top_p={d:.2}, min_p={d:.2}, think={}, tools={}\n", .{
        msgs.items.len, prompt.len, sample_cfg.temperature, sample_cfg.think_temperature orelse sample_cfg.temperature, sample_cfg.top_p, sample_cfg.min_p, thinking, tools_str != null,
    });
    engine.in_side_req = is_side_req;
    engine.req_vision_hash = vis_hash;
    engine.vision_embeds = if (all_vis.items.len > 0) all_vis.items else null;
    engine.vision_cursor = 0;
    defer {
        engine.in_side_req = false;
        engine.req_vision_hash = 0;
        engine.vision_embeds = null;
        engine.vision_cursor = 0;
    }
    const created = @divTrunc(Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s);
    const id = try std.fmt.allocPrint(a, "chatcmpl-{d}", .{Io.Clock.awake.now(io).nanoseconds});

    if (stream_mode) {
        const response = &(stream_resp.?);
        try response.writer.writeAll(": prefill\n\n");
        try response.writer.flush();
        try writer.interface.flush();

        const st0 = engine.stats();
        var streamer: LiveStreamer = .{
            .io = io,
            .engine = engine,
            .base_hits = st0.hits,
            .base_misses = st0.misses,
            .start_ts = Io.Clock.awake.now(io),
            .alloc = a,
            .writer = &response.writer,
            .socket_writer = &writer.interface,
            .id = id,
            .created = created,
            .model = req_model,
            .in_think = thinking,
        };
        engine.cancel_cb = .{ .ctx = &streamer, .check = LiveStreamer.checkCancel };
        defer engine.cancel_cb = null;
        const result = try generate.runEx(io, engine, a, prompt, max, sample_cfg, .{
            .ctx = &streamer,
            .on_piece = LiveStreamer.onPiece,
        });
        try streamer.flushTagBuf();
        if (streamer.in_tool) try streamer.finishToolCapture();
        if (!is_side_req) {
            if (streamer.first_tool_id) |ftid| {
                engine.rememberAssistantTurn(ftid, result.output_ids, thinking);
            }
        }
        const finish_reason: []const u8 = if (streamer.emitted_tools > 0) "tool_calls" else result.reason;
        if (engine.profile_detail) engine.printDecodeProfile();
        std.debug.print("[serve] prompt {d} (reused {d}) in {d:.2}s | gen {d} in {d:.2}s ({d:.1} tok/s) | tools {d} | {s}\n", .{
            result.input_tokens,
            result.reused_tokens,
            result.prefill_secs,
            result.generated,
            result.decode_secs,
            if (result.decode_secs > 0) @as(f64, @floatFromInt(result.generated)) / result.decode_secs else 0,
            streamer.emitted_tools,
            finish_reason,
        });
        const finish = try std.json.Stringify.valueAlloc(a, .{
            .id = id,
            .object = "chat.completion.chunk",
            .created = created,
            .model = req_model,
            .choices = .{.{ .index = 0, .delta = .{}, .finish_reason = finish_reason }},
            .usage = .{ .prompt_tokens = result.input_tokens, .completion_tokens = result.generated, .total_tokens = result.input_tokens + result.generated, .prompt_tokens_details = .{ .cached_tokens = result.reused_tokens } },
        }, .{});
        try response.writer.print("data: {s}\n\ndata: [DONE]\n\n", .{finish});
        return response.end();
    }

    const result = generate.runEx(io, engine, a, prompt, max, sample_cfg, null) catch |err| {
        if (err == error.InvalidTokenBudget) return badRequest(&req, a, "The prompt and requested completion exceed the context or the completion limit is zero.");
        const output = try std.json.Stringify.valueAlloc(a, .{ .@"error" = .{ .message = @errorName(err) } }, .{});
        return req.respond(output, .{ .extra_headers = json_hdr, .keep_alive = false, .status = .internal_server_error });
    };

    const parsed_out = try parseModelOutput(a, result.text, thinking);
    const finish_reason: []const u8 = if (parsed_out.tool_calls.len > 0) "tool_calls" else result.reason;

    std.debug.print("[serve] prompt {d} (reused {d}) in {d:.2}s | gen {d} in {d:.2}s ({d:.1} tok/s) | tools {d} | {s}\n", .{
        result.input_tokens,
        result.reused_tokens,
        result.prefill_secs,
        result.generated,
        result.decode_secs,
        if (result.decode_secs > 0) @as(f64, @floatFromInt(result.generated)) / result.decode_secs else 0,
        parsed_out.tool_calls.len,
        finish_reason,
    });

    const ToolCallOut = struct {
        id: []const u8,
        type: []const u8,
        function: struct { name: []const u8, arguments: []const u8 },
    };
    const tc_out = try a.alloc(ToolCallOut, parsed_out.tool_calls.len);
    for (parsed_out.tool_calls, 0..) |tc, i| {
        tc_out[i] = .{ .id = tc.id, .type = "function", .function = .{ .name = tc.name, .arguments = tc.arguments } };
    }
    const output = if (tc_out.len > 0)
        try std.json.Stringify.valueAlloc(a, .{
            .id = id,
            .object = "chat.completion",
            .created = created,
            .model = req_model,
            .choices = .{.{
                .index = 0,
                .message = .{
                    .role = "assistant",
                    .content = if (parsed_out.content.len > 0) parsed_out.content else null,
                    .reasoning_content = if (parsed_out.reasoning.len > 0) parsed_out.reasoning else null,
                    .tool_calls = tc_out,
                },
                .finish_reason = finish_reason,
            }},
            .usage = .{ .prompt_tokens = result.input_tokens, .completion_tokens = result.generated, .total_tokens = result.input_tokens + result.generated, .prompt_tokens_details = .{ .cached_tokens = result.reused_tokens } },
        }, .{})
    else
        try std.json.Stringify.valueAlloc(a, .{
            .id = id,
            .object = "chat.completion",
            .created = created,
            .model = req_model,
            .choices = .{.{
                .index = 0,
                .message = .{
                    .role = "assistant",
                    .content = parsed_out.content,
                    .reasoning_content = if (parsed_out.reasoning.len > 0) parsed_out.reasoning else null,
                },
                .finish_reason = finish_reason,
            }},
            .usage = .{ .prompt_tokens = result.input_tokens, .completion_tokens = result.generated, .total_tokens = result.input_tokens + result.generated, .prompt_tokens_details = .{ .cached_tokens = result.reused_tokens } },
        }, .{});
    return req.respond(output, .{ .extra_headers = json_hdr, .keep_alive = false });
}

fn badRequest(req: *std.http.Server.Request, a: std.mem.Allocator, message: []const u8) !void {
    const output = try std.json.Stringify.valueAlloc(a, .{ .@"error" = .{ .message = message } }, .{});
    return req.respond(output, .{ .extra_headers = json_hdr, .keep_alive = false, .status = .bad_request });
}
