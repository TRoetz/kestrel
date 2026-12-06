const std = @import("std");

pub const ParamType = enum {
    string,
    non_string,
    unknown,
};

pub const ToolSchemaRegistry = struct {
    alloc: std.mem.Allocator,
    map: std.StringHashMapUnmanaged(ParamType) = .empty,

    pub fn init(alloc: std.mem.Allocator) ToolSchemaRegistry {
        return .{ .alloc = alloc };
    }

    pub fn deinit(self: *ToolSchemaRegistry) void {
        var it = self.map.keyIterator();
        while (it.next()) |k| self.alloc.free(k.*);
        self.map.deinit(self.alloc);
    }

    pub fn loadFromToolsValue(self: *ToolSchemaRegistry, tools_val: std.json.Value) !void {
        if (tools_val != .array) return;
        for (tools_val.array.items) |item| {
            if (item != .object) continue;
            const fn_obj = if (item.object.get("function")) |fv|
                (if (fv == .object) fv.object else continue)
            else
                item.object;
            const name_v = fn_obj.get("name") orelse continue;
            if (name_v != .string or name_v.string.len == 0) continue;
            const fname = name_v.string;
            const params_v = fn_obj.get("parameters") orelse continue;
            if (params_v != .object) continue;
            const props_v = params_v.object.get("properties") orelse continue;
            if (props_v != .object) continue;
            var it = props_v.object.iterator();
            while (it.next()) |entry| {
                const pname = entry.key_ptr.*;
                const pspec = entry.value_ptr.*;
                var ptype: ParamType = .unknown;
                if (pspec == .object) {
                    if (pspec.object.get("type")) |tv| {
                        if (tv == .string) {
                            if (std.mem.eql(u8, tv.string, "string")) {
                                ptype = .string;
                            } else if (std.mem.eql(u8, tv.string, "number") or
                                std.mem.eql(u8, tv.string, "integer") or
                                std.mem.eql(u8, tv.string, "boolean") or
                                std.mem.eql(u8, tv.string, "array") or
                                std.mem.eql(u8, tv.string, "object") or
                                std.mem.eql(u8, tv.string, "null"))
                            {
                                ptype = .non_string;
                            }
                        } else if (tv == .array) {
                            var has_str = false;
                            var has_non_str = false;
                            for (tv.array.items) |t_item| {
                                if (t_item != .string) continue;
                                if (std.mem.eql(u8, t_item.string, "string")) {
                                    has_str = true;
                                } else if (!std.mem.eql(u8, t_item.string, "null")) {
                                    has_non_str = true;
                                }
                            }
                            if (has_str and !has_non_str) ptype = .string else if (has_non_str and !has_str) ptype = .non_string;
                        }
                    }
                }
                const key = try std.fmt.allocPrint(self.alloc, "{s}\x00{s}", .{ fname, pname });
                const gop = try self.map.getOrPut(self.alloc, key);
                if (gop.found_existing) {
                    self.alloc.free(key);
                }
                gop.value_ptr.* = ptype;
            }
        }
    }

    pub fn lookup(self: *const ToolSchemaRegistry, func_name: []const u8, param_name: []const u8) ParamType {
        var stack_buf: [256]u8 = undefined;
        if (func_name.len + 1 + param_name.len <= stack_buf.len) {
            @memcpy(stack_buf[0..func_name.len], func_name);
            stack_buf[func_name.len] = 0;
            @memcpy(stack_buf[func_name.len + 1 ..][0..param_name.len], param_name);
            return self.map.get(stack_buf[0 .. func_name.len + 1 + param_name.len]) orelse .unknown;
        }
        const key = std.fmt.allocPrint(self.alloc, "{s}\x00{s}", .{ func_name, param_name }) catch return .unknown;
        defer self.alloc.free(key);
        return self.map.get(key) orelse .unknown;
    }
};

/// Streaming UTF-8 decoder that never drops valid characters when multi-byte sequences
/// straddle BPE token boundaries. Invalid bytes are replaced with U+FFFD.
pub const Utf8Stream = struct {
    pending: [4]u8 = undefined,
    pending_len: usize = 0,

    pub fn push(self: *Utf8Stream, alloc: std.mem.Allocator, input: []const u8, out: *std.ArrayList(u8)) !void {
        if (input.len == 0) return;
        var combined_stack: [512]u8 = undefined;
        var heap_buf: ?[]u8 = null;
        defer if (heap_buf) |b| alloc.free(b);

        const total = self.pending_len + input.len;
        const data: []const u8 = if (self.pending_len == 0)
            input
        else if (total <= combined_stack.len) blk: {
            @memcpy(combined_stack[0..self.pending_len], self.pending[0..self.pending_len]);
            @memcpy(combined_stack[self.pending_len..total], input);
            break :blk combined_stack[0..total];
        } else blk: {
            const b = try alloc.alloc(u8, total);
            heap_buf = b;
            @memcpy(b[0..self.pending_len], self.pending[0..self.pending_len]);
            @memcpy(b[self.pending_len..total], input);
            break :blk b;
        };
        self.pending_len = 0;

        var i: usize = 0;
        while (i < data.len) {
            const b0 = data[i];
            if (b0 < 0x80) {
                const start = i;
                i += 1;
                while (i < data.len and data[i] < 0x80) : (i += 1) {}
                try out.appendSlice(alloc, data[start..i]);
                continue;
            }
            const seq_len: usize = std.unicode.utf8ByteSequenceLength(b0) catch {
                try out.appendSlice(alloc, "\xef\xbf\xbd");
                i += 1;
                continue;
            };
            if (i + seq_len > data.len) {
                // Check if the bytes present so far are valid continuation bytes.
                var valid_prefix = true;
                var j: usize = i + 1;
                while (j < data.len) : (j += 1) {
                    if ((data[j] & 0xC0) != 0x80) {
                        valid_prefix = false;
                        break;
                    }
                }
                if (valid_prefix) {
                    const rem = data.len - i;
                    @memcpy(self.pending[0..rem], data[i..data.len]);
                    self.pending_len = rem;
                    break;
                } else {
                    try out.appendSlice(alloc, "\xef\xbf\xbd");
                    i += 1;
                    continue;
                }
            }
            if (std.unicode.utf8ValidateSlice(data[i..][0..seq_len])) {
                try out.appendSlice(alloc, data[i..][0..seq_len]);
                i += seq_len;
            } else {
                try out.appendSlice(alloc, "\xef\xbf\xbd");
                i += 1;
            }
        }
    }

    pub fn flush(self: *Utf8Stream, alloc: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
        if (self.pending_len > 0) {
            try out.appendSlice(alloc, "\xef\xbf\xbd");
            self.pending_len = 0;
        }
    }
};

pub fn appendJsonStringEscaped(alloc: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8) !void {
    for (text) |c| {
        switch (c) {
            '"' => try out.appendSlice(alloc, "\\\""),
            '\\' => try out.appendSlice(alloc, "\\\\"),
            '\n' => try out.appendSlice(alloc, "\\n"),
            '\r' => try out.appendSlice(alloc, "\\r"),
            '\t' => try out.appendSlice(alloc, "\\t"),
            0x08 => try out.appendSlice(alloc, "\\b"),
            0x0C => try out.appendSlice(alloc, "\\f"),
            else => {
                if (c < 0x20) {
                    var hex_buf: [6]u8 = undefined;
                    const s = std.fmt.bufPrint(&hex_buf, "\\u00{x:0>2}", .{c}) catch unreachable;
                    try out.appendSlice(alloc, s);
                } else {
                    try out.append(alloc, c);
                }
            },
        }
    }
}

pub const Sink = struct {
    ctx: *anyopaque,
    on_reasoning: *const fn (ctx: *anyopaque, text: []const u8) anyerror!void,
    on_content: *const fn (ctx: *anyopaque, text: []const u8) anyerror!void,
    on_tool_start: *const fn (ctx: *anyopaque, index: usize, id: []const u8, name: []const u8) anyerror!void,
    on_tool_args: *const fn (ctx: *anyopaque, index: usize, args_delta: []const u8) anyerror!void,
    on_tool_end: *const fn (ctx: *anyopaque, index: usize) anyerror!void,
};

pub const ParsedCall = struct {
    id: []const u8,
    name: []const u8,
    arguments: []const u8,
};

pub const CollectedOutput = struct {
    reasoning: []const u8,
    content: []const u8,
    tool_calls: []const ParsedCall,
};

const TagMatch = struct {
    start: usize,
    after_name: usize,
    end: usize,
};

fn findTag(buf: []const u8, start_pos: usize, want_close: bool, tag_name: []const u8) ?TagMatch {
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

/// Returns how many bytes at the tail of `buf` could be the start of one of `markers`.
fn suffixHoldback(buf: []const u8, markers: []const []const u8) usize {
    if (buf.len == 0) return 0;
    var max_len: usize = 0;
    for (markers) |m| {
        if (m.len > max_len) max_len = m.len;
    }
    const max_check = @min(buf.len, max_len -| 1);
    var k = max_check;
    while (k > 0) : (k -= 1) {
        const tail = buf[buf.len - k ..];
        if (tail[0] != '<' and tail[0] != '\n' and tail[0] != '\r') continue;
        for (markers) |m| {
            if (k < m.len and std.mem.startsWith(u8, m, tail)) return k;
        }
    }
    return 0;
}

fn isPossibleJsonLiteralStart(s: []const u8) bool {
    const t = std.mem.trimStart(u8, s, " \t\r\n");
    if (t.len == 0) return true;
    const c = t[0];
    return c == '{' or c == '[' or c == '"' or c == '-' or (c >= '0' and c <= '9') or c == 't' or c == 'f' or c == 'n';
}

fn isValidJsonLiteral(alloc: std.mem.Allocator, s: []const u8) bool {
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0) return false;
    if (std.mem.eql(u8, t, "true") or std.mem.eql(u8, t, "false") or std.mem.eql(u8, t, "null")) return true;
    if (t[0] == '{' or t[0] == '[' or t[0] == '"') {
        var parsed = std.json.parseFromSlice(std.json.Value, alloc, t, .{}) catch return false;
        parsed.deinit();
        return true;
    }
    if (t[0] == '-' or (t[0] >= '0' and t[0] <= '9')) {
        var parsed = std.json.parseFromSlice(std.json.Value, alloc, t, .{}) catch return false;
        const ok = (parsed.value == .integer or parsed.value == .float);
        parsed.deinit();
        return ok;
    }
    return false;
}

fn extractFuncName(tag_body: []const u8, is_invoke: bool) ?[]const u8 {
    if (!is_invoke) {
        const eq = std.mem.indexOfScalar(u8, tag_body, '=') orelse return null;
        const name = std.mem.trim(u8, tag_body[eq + 1 ..], " \r\n\t\"'");
        return if (name.len > 0) name else null;
    }
    const np = std.mem.indexOf(u8, tag_body, "name=") orelse return null;
    const rest = std.mem.trimStart(u8, tag_body[np + "name=".len ..], " \t");
    if (rest.len == 0) return null;
    if (rest[0] == '"' or rest[0] == '\'') {
        const q = rest[0];
        const end = std.mem.indexOfScalarPos(u8, rest, 1, q) orelse rest.len;
        const name = std.mem.trim(u8, rest[1..end], " \r\n\t");
        return if (name.len > 0) name else null;
    }
    var end: usize = 0;
    while (end < rest.len and rest[end] != ' ' and rest[end] != '\t' and rest[end] != '\r' and rest[end] != '\n') : (end += 1) {}
    return if (end > 0) rest[0..end] else null;
}

fn extractParamKey(tag_body: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, tag_body, " \r\n\t");
    if (trimmed.len == 0) return null;
    if (trimmed[0] == '=') {
        const key = std.mem.trim(u8, trimmed[1..], " \r\n\t\"'");
        return if (key.len > 0) key else null;
    }
    if (std.mem.indexOf(u8, trimmed, "name=")) |np| {
        const rest = std.mem.trimStart(u8, trimmed[np + "name=".len ..], " \t");
        if (rest.len == 0) return null;
        if (rest[0] == '"' or rest[0] == '\'') {
            const q = rest[0];
            const end = std.mem.indexOfScalarPos(u8, rest, 1, q) orelse rest.len;
            const key = std.mem.trim(u8, rest[1..end], " \r\n\t");
            return if (key.len > 0) key else null;
        }
        var end: usize = 0;
        while (end < rest.len and rest[end] != ' ' and rest[end] != '\t' and rest[end] != '\r' and rest[end] != '\n') : (end += 1) {}
        return if (end > 0) rest[0..end] else null;
    }
    return null;
}

/// Unified streaming & batch state-machine parser for Qwen4 `<think>`, content, and XML/JSON `<tool_call>` output.
pub const Parser = struct {
    pub const State = enum {
        thinking,
        content,
        tool_header,
        func_body,
        param_value,
        json_tool,
    };

    const ParamMode = enum {
        buffering_typed,
        streaming_string,
    };

    alloc: std.mem.Allocator,
    sink: Sink,
    schemas: ?*const ToolSchemaRegistry = null,
    id_prefix: []const u8 = "kestrel",

    state: State,
    buf: std.ArrayList(u8) = .empty,
    utf8_reasoning: Utf8Stream = .{},
    utf8_content: Utf8Stream = .{},
    utf8_param: Utf8Stream = .{},
    scratch: std.ArrayList(u8) = .empty,
    esc_scratch: std.ArrayList(u8) = .empty,

    // Active tool-call tracking
    emitted_tools: usize = 0,
    first_tool_id: ?[]const u8 = null,
    in_tool_call_wrapper: bool = false,
    active_tool_open: bool = false,
    active_func_name: []const u8 = "",
    active_tool_is_invoke: bool = false,
    active_param_count: usize = 0,
    trim_leading_content_ws: bool = false,

    // Active parameter tracking
    active_param_key: []const u8 = "",
    active_param_type: ParamType = .unknown,
    param_mode: ParamMode = .buffering_typed,
    param_stripped_leading_nl: bool = false,

    pub fn init(
        alloc: std.mem.Allocator,
        sink: Sink,
        start_in_think: bool,
        schemas: ?*const ToolSchemaRegistry,
        id_prefix: []const u8,
    ) Parser {
        return .{
            .alloc = alloc,
            .sink = sink,
            .schemas = schemas,
            .id_prefix = id_prefix,
            .state = if (start_in_think) .thinking else .content,
        };
    }

    pub fn deinit(self: *Parser) void {
        self.buf.deinit(self.alloc);
        self.scratch.deinit(self.alloc);
        self.esc_scratch.deinit(self.alloc);
    }

    pub fn inThinking(self: *const Parser) bool {
        return self.state == .thinking;
    }

    pub fn inTool(self: *const Parser) bool {
        return self.state == .tool_header or self.state == .func_body or self.state == .param_value or self.state == .json_tool;
    }

    pub fn feed(self: *Parser, piece: []const u8) !void {
        if (piece.len == 0) return;

        // Fast-path exact special control tokens from the Qwen4 tokenizer.
        if (std.mem.eql(u8, piece, "<think>")) {
            if (!self.inTool()) {
                try self.flushPendingNonTool();
                self.state = .thinking;
            }
            return;
        }
        if (std.mem.eql(u8, piece, "</think>")) {
            if (self.state == .thinking) {
                try self.flushPendingNonTool();
                self.state = .content;
                self.trim_leading_content_ws = true;
            }
            return;
        }
        if (std.mem.eql(u8, piece, "<tool_call>")) {
            if (self.inTool()) {
                try self.closeActiveTool();
            } else {
                try self.flushPendingNonTool();
            }
            self.enterToolHeader(true);
            return;
        }
        if (std.mem.eql(u8, piece, "</tool_call>")) {
            if (self.inTool()) {
                try self.closeActiveTool();
            }
            return;
        }

        try self.buf.appendSlice(self.alloc, piece);
        try self.pump();
    }

    pub fn finish(self: *Parser) !void {
        try self.pump();
        switch (self.state) {
            .thinking => {
                if (self.buf.items.len > 0) {
                    try self.emitReasoningBytes(self.buf.items);
                    self.buf.clearRetainingCapacity();
                }
                try self.flushReasoningUtf8();
            },
            .content => {
                if (self.buf.items.len > 0) {
                    try self.emitContentBytes(self.buf.items);
                    self.buf.clearRetainingCapacity();
                }
                try self.flushContentUtf8();
            },
            .tool_header, .func_body, .param_value, .json_tool => {
                try self.closeActiveTool();
            },
        }
    }

    fn consumeBuf(self: *Parser, n: usize) void {
        if (n == 0) return;
        if (n >= self.buf.items.len) {
            self.buf.clearRetainingCapacity();
            return;
        }
        const rem = self.buf.items.len - n;
        std.mem.copyForwards(u8, self.buf.items[0..rem], self.buf.items[n..]);
        self.buf.items.len = rem;
    }

    fn flushPendingNonTool(self: *Parser) !void {
        if (self.state == .thinking) {
            if (self.buf.items.len > 0) {
                try self.emitReasoningBytes(self.buf.items);
                self.buf.clearRetainingCapacity();
            }
            try self.flushReasoningUtf8();
        } else if (self.state == .content) {
            if (self.buf.items.len > 0) {
                try self.emitContentBytes(self.buf.items);
                self.buf.clearRetainingCapacity();
            }
            try self.flushContentUtf8();
        }
    }

    fn emitReasoningBytes(self: *Parser, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        self.scratch.clearRetainingCapacity();
        try self.utf8_reasoning.push(self.alloc, bytes, &self.scratch);
        if (self.scratch.items.len > 0) {
            try self.sink.on_reasoning(self.sink.ctx, self.scratch.items);
        }
    }

    fn flushReasoningUtf8(self: *Parser) !void {
        self.scratch.clearRetainingCapacity();
        try self.utf8_reasoning.flush(self.alloc, &self.scratch);
        if (self.scratch.items.len > 0) {
            try self.sink.on_reasoning(self.sink.ctx, self.scratch.items);
        }
    }

    fn emitContentBytes(self: *Parser, bytes: []const u8) !void {
        var slice = bytes;
        if (self.trim_leading_content_ws) {
            slice = std.mem.trimStart(u8, slice, " \t\r\n");
            if (slice.len == 0) return;
            self.trim_leading_content_ws = false;
        }
        if (slice.len == 0) return;
        self.scratch.clearRetainingCapacity();
        try self.utf8_content.push(self.alloc, slice, &self.scratch);
        if (self.scratch.items.len > 0) {
            try self.sink.on_content(self.sink.ctx, self.scratch.items);
        }
    }

    fn flushContentUtf8(self: *Parser) !void {
        self.scratch.clearRetainingCapacity();
        try self.utf8_content.flush(self.alloc, &self.scratch);
        if (self.scratch.items.len > 0) {
            try self.sink.on_content(self.sink.ctx, self.scratch.items);
        }
    }

    fn emitParamStringBytes(self: *Parser, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        self.scratch.clearRetainingCapacity();
        try self.utf8_param.push(self.alloc, bytes, &self.scratch);
        if (self.scratch.items.len > 0) {
            self.esc_scratch.clearRetainingCapacity();
            try appendJsonStringEscaped(self.alloc, &self.esc_scratch, self.scratch.items);
            if (self.esc_scratch.items.len > 0) {
                try self.sink.on_tool_args(self.sink.ctx, self.emitted_tools, self.esc_scratch.items);
            }
        }
    }

    fn flushParamStringUtf8(self: *Parser) !void {
        self.scratch.clearRetainingCapacity();
        try self.utf8_param.flush(self.alloc, &self.scratch);
        if (self.scratch.items.len > 0) {
            self.esc_scratch.clearRetainingCapacity();
            try appendJsonStringEscaped(self.alloc, &self.esc_scratch, self.scratch.items);
            if (self.esc_scratch.items.len > 0) {
                try self.sink.on_tool_args(self.sink.ctx, self.emitted_tools, self.esc_scratch.items);
            }
        }
    }

    fn enterToolHeader(self: *Parser, has_wrapper: bool) void {
        self.state = .tool_header;
        self.in_tool_call_wrapper = has_wrapper;
        self.active_tool_open = false;
        self.active_func_name = "";
        self.active_tool_is_invoke = false;
        self.active_param_count = 0;
        self.active_param_key = "";
        self.utf8_param = .{};
    }

    fn openToolCall(self: *Parser, func_name: []const u8, is_invoke: bool) !void {
        const id = try std.fmt.allocPrint(self.alloc, "call_{s}_{d}", .{ self.id_prefix, self.emitted_tools });
        const owned_name = try self.alloc.dupe(u8, func_name);
        if (self.first_tool_id == null) self.first_tool_id = id;
        self.active_tool_open = true;
        self.active_func_name = owned_name;
        self.active_tool_is_invoke = is_invoke;
        self.active_param_count = 0;
        try self.sink.on_tool_start(self.sink.ctx, self.emitted_tools, id, owned_name);
        try self.sink.on_tool_args(self.sink.ctx, self.emitted_tools, "{");
        self.state = .func_body;
    }

    fn openParam(self: *Parser, key: []const u8) !void {
        const owned_key = try self.alloc.dupe(u8, key);
        self.active_param_key = owned_key;
        self.active_param_type = if (self.schemas) |sc| sc.lookup(self.active_func_name, owned_key) else .unknown;
        self.param_stripped_leading_nl = false;
        self.utf8_param = .{};
        self.state = .param_value;

        // Emit key prefix now: `,"key":` or `"key":`
        self.esc_scratch.clearRetainingCapacity();
        if (self.active_param_count > 0) try self.esc_scratch.append(self.alloc, ',');
        try self.esc_scratch.append(self.alloc, '"');
        try appendJsonStringEscaped(self.alloc, &self.esc_scratch, owned_key);
        try self.esc_scratch.appendSlice(self.alloc, "\":");

        if (self.active_param_type == .string) {
            try self.esc_scratch.append(self.alloc, '"');
            self.param_mode = .streaming_string;
        } else {
            self.param_mode = .buffering_typed;
        }
        try self.sink.on_tool_args(self.sink.ctx, self.emitted_tools, self.esc_scratch.items);
    }

    fn promoteParamToString(self: *Parser) !void {
        if (self.param_mode == .streaming_string) return;
        self.param_mode = .streaming_string;
        try self.sink.on_tool_args(self.sink.ctx, self.emitted_tools, "\"");
    }

    fn closeParam(self: *Parser, final_bytes: []const u8) !void {
        // Strip at most one trailing \r\n or \n before </parameter> per Qwen4 template.
        var body = final_bytes;
        if (body.len > 0 and body[body.len - 1] == '\n') {
            body = body[0 .. body.len - 1];
            if (body.len > 0 and body[body.len - 1] == '\r') body = body[0 .. body.len - 1];
        }

        if (self.param_mode == .streaming_string) {
            try self.emitParamStringBytes(body);
            try self.flushParamStringUtf8();
            try self.sink.on_tool_args(self.sink.ctx, self.emitted_tools, "\"");
        } else {
            const trimmed = std.mem.trim(u8, body, " \t\r\n");
            if (self.active_param_type != .string and isValidJsonLiteral(self.alloc, trimmed)) {
                try self.sink.on_tool_args(self.sink.ctx, self.emitted_tools, trimmed);
            } else {
                try self.sink.on_tool_args(self.sink.ctx, self.emitted_tools, "\"");
                try self.emitParamStringBytes(body);
                try self.flushParamStringUtf8();
                try self.sink.on_tool_args(self.sink.ctx, self.emitted_tools, "\"");
            }
        }
        self.active_param_count += 1;
        self.active_param_key = "";
        self.state = .func_body;
    }

    fn closeActiveTool(self: *Parser) !void {
        if (self.state == .param_value) {
            var body = self.buf.items;
            if (!self.param_stripped_leading_nl) {
                if (body.len > 0 and body[0] == '\r') body = body[1..];
                if (body.len > 0 and body[0] == '\n') body = body[1..];
                self.param_stripped_leading_nl = true;
            }
            const dup = try self.alloc.dupe(u8, body);
            self.buf.clearRetainingCapacity();
            try self.closeParam(dup);
        }

        if (self.state == .json_tool or (self.state == .tool_header and !self.active_tool_open)) {
            const trimmed = std.mem.trim(u8, self.buf.items, " \t\r\n");
            if (trimmed.len > 0) {
                try self.tryEmitJsonTool(trimmed);
            }
            self.buf.clearRetainingCapacity();
            self.state = .content;
            return;
        }

        if (self.active_tool_open) {
            try self.sink.on_tool_args(self.sink.ctx, self.emitted_tools, "}");
            try self.sink.on_tool_end(self.sink.ctx, self.emitted_tools);
            self.emitted_tools += 1;
            self.active_tool_open = false;
        }
        self.buf.clearRetainingCapacity();
        self.state = .content;
    }

    fn tryEmitJsonTool(self: *Parser, raw: []const u8) !void {
        // Strip optional markdown code fences around JSON tool calls.
        var body = raw;
        if (std.mem.startsWith(u8, body, "```")) {
            if (std.mem.indexOfScalar(u8, body, '\n')) |nl| {
                body = std.mem.trim(u8, body[nl + 1 ..], " \t\r\n");
                if (std.mem.endsWith(u8, body, "```")) {
                    body = std.mem.trim(u8, body[0 .. body.len - 3], " \t\r\n");
                }
            }
        }
        var parsed = std.json.parseFromSlice(std.json.Value, self.alloc, body, .{}) catch return;
        defer parsed.deinit();
        if (parsed.value != .object) return;
        const obj = parsed.value.object;
        const name_v = obj.get("name") orelse return;
        if (name_v != .string or name_v.string.len == 0) return;
        const args_str: []const u8 = if (obj.get("arguments") orelse obj.get("parameters")) |av| switch (av) {
            .string => |s| s,
            else => try std.json.Stringify.valueAlloc(self.alloc, av, .{}),
        } else "{}";
        const id = try std.fmt.allocPrint(self.alloc, "call_{s}_{d}", .{ self.id_prefix, self.emitted_tools });
        const owned_name = try self.alloc.dupe(u8, name_v.string);
        if (self.first_tool_id == null) self.first_tool_id = id;
        try self.sink.on_tool_start(self.sink.ctx, self.emitted_tools, id, owned_name);
        try self.sink.on_tool_args(self.sink.ctx, self.emitted_tools, args_str);
        try self.sink.on_tool_end(self.sink.ctx, self.emitted_tools);
        self.emitted_tools += 1;
    }

    fn pump(self: *Parser) !void {
        while (true) {
            const before_state = self.state;
            const before_len = self.buf.items.len;
            switch (self.state) {
                .thinking => try self.pumpThinking(),
                .content => try self.pumpContent(),
                .tool_header => try self.pumpToolHeader(),
                .func_body => try self.pumpFuncBody(),
                .param_value => try self.pumpParamValue(),
                .json_tool => try self.pumpJsonTool(),
            }
            if (self.state == before_state and self.buf.items.len == before_len) break;
        }
    }

    fn pumpThinking(self: *Parser) !void {
        const b = self.buf.items;
        if (b.len == 0) return;

        // Check for </think> or unclosed <tool_call> jumping straight out of thinking.
        const m_end = findTag(b, 0, true, "think");
        const m_tc = findTag(b, 0, false, "tool_call");
        var first: ?TagMatch = m_end;
        var is_tc = false;
        if (m_tc) |mt| {
            if (first == null or mt.start < first.?.start) {
                first = mt;
                is_tc = true;
            }
        }
        if (first) |m| {
            if (m.start > 0) try self.emitReasoningBytes(b[0..m.start]);
            try self.flushReasoningUtf8();
            self.consumeBuf(m.end);
            if (is_tc) {
                self.enterToolHeader(true);
            } else {
                self.state = .content;
                self.trim_leading_content_ws = true;
            }
            return;
        }

        const hold = suffixHoldback(b, &.{ "</think>", "<tool_call>" });
        const emit_n = b.len - hold;
        if (emit_n > 0) {
            try self.emitReasoningBytes(b[0..emit_n]);
            self.consumeBuf(emit_n);
        }
    }

    fn pumpContent(self: *Parser) !void {
        const b = self.buf.items;
        if (b.len == 0) return;

        // Look for any opening tool tag, <think>, or stray closing tool tag.
        const m_tc = findTag(b, 0, false, "tool_call");
        const m_fc = findTag(b, 0, false, "function_calls");
        const m_fn = findTag(b, 0, false, "function");
        const m_inv = findTag(b, 0, false, "invoke");
        const m_th = findTag(b, 0, false, "think");
        const m_stray_tc = findTag(b, 0, true, "tool_call");
        const m_stray_fn = findTag(b, 0, true, "function");
        const m_stray_fc = findTag(b, 0, true, "function_calls");
        const m_stray_inv = findTag(b, 0, true, "invoke");

        const MatchKind = enum { tool_call, func_calls, func, invoke, think, stray };
        var best_m: ?TagMatch = null;
        var best_k: MatchKind = .stray;

        const candidates = [_]struct { m: ?TagMatch, k: MatchKind }{
            .{ .m = m_tc, .k = .tool_call },
            .{ .m = m_fc, .k = .func_calls },
            .{ .m = m_fn, .k = .func },
            .{ .m = m_inv, .k = .invoke },
            .{ .m = m_th, .k = .think },
            .{ .m = m_stray_tc, .k = .stray },
            .{ .m = m_stray_fn, .k = .stray },
            .{ .m = m_stray_fc, .k = .stray },
            .{ .m = m_stray_inv, .k = .stray },
        };
        for (candidates) |cand| {
            if (cand.m) |cm| {
                // Only treat `<function...>` as a tool call when it has `=` (not prose like `<function>`).
                if (cand.k == .func) {
                    if (extractFuncName(b[cm.after_name .. cm.end - 1], false) == null) continue;
                }
                if (cand.k == .invoke) {
                    if (extractFuncName(b[cm.after_name .. cm.end - 1], true) == null) continue;
                }
                if (best_m == null or cm.start < best_m.?.start) {
                    best_m = cm;
                    best_k = cand.k;
                }
            }
        }

        if (best_m) |m| {
            if (m.start > 0) try self.emitContentBytes(b[0..m.start]);
            try self.flushContentUtf8();
            switch (best_k) {
                .tool_call, .func_calls => {
                    self.consumeBuf(m.end);
                    self.enterToolHeader(true);
                },
                .func => {
                    const fname = extractFuncName(b[m.after_name .. m.end - 1], false).?;
                    const dup_name = try self.alloc.dupe(u8, fname);
                    self.consumeBuf(m.end);
                    self.enterToolHeader(false);
                    try self.openToolCall(dup_name, false);
                },
                .invoke => {
                    const fname = extractFuncName(b[m.after_name .. m.end - 1], true).?;
                    const dup_name = try self.alloc.dupe(u8, fname);
                    self.consumeBuf(m.end);
                    self.enterToolHeader(false);
                    try self.openToolCall(dup_name, true);
                },
                .think => {
                    self.consumeBuf(m.end);
                    self.state = .thinking;
                },
                .stray => {
                    self.consumeBuf(m.end);
                },
            }
            return;
        }

        // Check if tail has an incomplete `<...` that could still become a tool/think tag.
        if (std.mem.lastIndexOfScalar(u8, b, '<')) |last_lt| {
            const tail = b[last_lt..];
            if (std.mem.indexOfScalar(u8, tail, '>') == null and tail.len < 64) {
                const could_be_tag = isContentTagPrefix(tail);
                if (could_be_tag) {
                    if (last_lt > 0) {
                        try self.emitContentBytes(b[0..last_lt]);
                        self.consumeBuf(last_lt);
                    }
                    return;
                }
            }
        }

        try self.emitContentBytes(b);
        self.buf.clearRetainingCapacity();
    }

    fn isContentTagPrefix(tail: []const u8) bool {
        const prefixes = [_][]const u8{
            "<tool_call>",
            "</tool_call>",
            "<function=",
            "</function>",
            "<function_calls>",
            "</function_calls>",
            "<invoke ",
            "</invoke>",
            "<think>",
            "<|",
            "</|",
        };
        if (tail.len == 1 or std.mem.eql(u8, tail, "</") or std.mem.eql(u8, tail, "< ") or std.mem.eql(u8, tail, "</ ")) return true;
        if (std.mem.startsWith(u8, tail, "<function=") or std.mem.startsWith(u8, tail, "<invoke ") or std.mem.startsWith(u8, tail, "<|") or std.mem.startsWith(u8, tail, "</|")) return true;
        for (prefixes) |p| {
            if (tail.len <= p.len and std.mem.startsWith(u8, p, tail)) return true;
        }
        return false;
    }

    fn pumpToolHeader(self: *Parser) !void {
        const b = self.buf.items;
        if (b.len == 0) return;

        const m_close = findTag(b, 0, true, "tool_call") orelse findTag(b, 0, true, "function_calls");
        const m_fn = findTag(b, 0, false, "function");
        const m_inv = findTag(b, 0, false, "invoke");
        const fn_before_close = if (m_fn) |mf| (m_close == null or mf.start < m_close.?.start) else false;
        const inv_before_close = if (m_inv) |mi| (m_close == null or mi.start < m_close.?.start) else false;

        if (fn_before_close or inv_before_close) {
            const pick_fn = if (fn_before_close and inv_before_close) (m_fn.?.start <= m_inv.?.start) else fn_before_close;
            if (pick_fn) {
                const m = m_fn.?;
                if (extractFuncName(b[m.after_name .. m.end - 1], false)) |fname| {
                    const dup = try self.alloc.dupe(u8, fname);
                    self.consumeBuf(m.end);
                    try self.openToolCall(dup, false);
                    return;
                }
            } else {
                const m = m_inv.?;
                if (extractFuncName(b[m.after_name .. m.end - 1], true)) |fname| {
                    const dup = try self.alloc.dupe(u8, fname);
                    self.consumeBuf(m.end);
                    try self.openToolCall(dup, true);
                    return;
                }
            }
        }

        if (m_close) |mc| {
            const inner = std.mem.trim(u8, b[0..mc.start], " \t\r\n");
            if (inner.len > 0) try self.tryEmitJsonTool(inner);
            self.consumeBuf(mc.end);
            self.state = .content;
            return;
        }

        // If first non-whitespace byte is '{' or '```', switch to JSON tool mode.
        const trimmed = std.mem.trimStart(u8, b, " \t\r\n");
        if (trimmed.len > 0) {
            if (trimmed[0] == '{' or std.mem.startsWith(u8, trimmed, "```")) {
                self.state = .json_tool;
                return;
            }
            // If a model forgot `</tool_call>` after `</function>` and resumed plain text, exit cleanly to `.content`.
            if (trimmed[0] != '<' and trimmed[0] != '`') {
                self.state = .content;
                return;
            }
        }
    }

    fn pumpFuncBody(self: *Parser) !void {
        const b = self.buf.items;
        if (b.len == 0) return;

        const m_param = findTag(b, 0, false, "parameter");
        const m_close_fn = findTag(b, 0, true, if (self.active_tool_is_invoke) "invoke" else "function");
        const m_close_tc = findTag(b, 0, true, "tool_call");
        const m_close_fc = findTag(b, 0, true, "function_calls");

        var earliest_close: ?TagMatch = m_close_fn;
        if (m_close_tc) |mc| if (earliest_close == null or mc.start < earliest_close.?.start) { earliest_close = mc; };
        if (m_close_fc) |mc| if (earliest_close == null or mc.start < earliest_close.?.start) { earliest_close = mc; };

        if (m_param) |mp| {
            if (earliest_close == null or mp.start < earliest_close.?.start) {
                if (extractParamKey(b[mp.after_name .. mp.end - 1])) |key| {
                    const dup = try self.alloc.dupe(u8, key);
                    self.consumeBuf(mp.end);
                    try self.openParam(dup);
                    return;
                }
            }
        }

        if (earliest_close) |mc| {
            const is_fn_close = (m_close_fn != null and mc.start == m_close_fn.?.start);
            self.consumeBuf(mc.end);
            if (self.active_tool_open) {
                try self.sink.on_tool_args(self.sink.ctx, self.emitted_tools, "}");
                try self.sink.on_tool_end(self.sink.ctx, self.emitted_tools);
                self.emitted_tools += 1;
                self.active_tool_open = false;
            }
            // If `</function>` closed, stay in `tool_header` briefly in case another `<function=...>` follows
            // or until `</tool_call>` arrives! Wait: if `</tool_call>` closed, return directly to `.content`.
            if (is_fn_close and self.in_tool_call_wrapper) {
                self.state = .tool_header;
            } else {
                self.state = .content;
            }
            return;
        }
    }

    fn pumpParamValue(self: *Parser) !void {
        if (!self.param_stripped_leading_nl) {
            if (self.buf.items.len == 0) return;
            if (self.buf.items[0] == '\r') {
                if (self.buf.items.len == 1) return; // wait for possible \n
                if (self.buf.items[1] == '\n') {
                    self.consumeBuf(2);
                } else {
                    self.consumeBuf(1);
                }
            } else if (self.buf.items[0] == '\n') {
                self.consumeBuf(1);
            }
            self.param_stripped_leading_nl = true;
        }

        const b = self.buf.items;
        if (b.len == 0) return;

        // Primary delimiter: </parameter>. Fallback ONLY if </tool_call> appears before </parameter>.
        const m_pclose = findTag(b, 0, true, "parameter");
        const m_tcclose = findTag(b, 0, true, "tool_call");
        if (m_pclose) |mp| {
            if (m_tcclose == null or mp.start < m_tcclose.?.start) {
                const val = try self.alloc.dupe(u8, b[0..mp.start]);
                self.consumeBuf(mp.end);
                try self.closeParam(val);
                return;
            }
        }
        if (m_tcclose) |mt| {
            const val = try self.alloc.dupe(u8, b[0..mt.start]);
            self.consumeBuf(mt.end);
            try self.closeParam(val);
            if (self.active_tool_open) {
                try self.sink.on_tool_args(self.sink.ctx, self.emitted_tools, "}");
                try self.sink.on_tool_end(self.sink.ctx, self.emitted_tools);
                self.emitted_tools += 1;
                self.active_tool_open = false;
            }
            self.state = .content;
            return;
        }

        // If buffering_typed, promote immediately to live string streaming as soon as
        // it cannot be a short JSON literal (e.g. starts with non-JSON char, or > 192 bytes without '{'/'[').
        if (self.param_mode == .buffering_typed) {
            const trimmed = std.mem.trimStart(u8, b, " \t\r\n");
            if (trimmed.len > 0) {
                const is_struct = trimmed[0] == '{' or trimmed[0] == '[';
                if (!isPossibleJsonLiteralStart(trimmed) or (!is_struct and b.len > 192)) {
                    try self.promoteParamToString();
                } else {
                    return; // keep buffering until </parameter>
                }
            } else {
                return;
            }
        }

        // Live-stream safe prefix of string value, holding back only a tiny suffix
        // that could be `\r\n</parameter>` or `</tool_call>` (<= 15 bytes).
        const hold = suffixHoldback(b, &.{
            "\r\n</parameter>",
            "\n</parameter>",
            "</parameter>",
            "\r\n</tool_call>",
            "\n</tool_call>",
            "</tool_call>",
        });
        const emit_n = b.len - hold;
        if (emit_n > 0) {
            try self.emitParamStringBytes(b[0..emit_n]);
            self.consumeBuf(emit_n);
        }
    }

    fn pumpJsonTool(self: *Parser) !void {
        const b = self.buf.items;
        if (b.len == 0) return;
        if (findTag(b, 0, true, "tool_call")) |mc| {
            const inner = std.mem.trim(u8, b[0..mc.start], " \t\r\n");
            if (inner.len > 0) try self.tryEmitJsonTool(inner);
            self.consumeBuf(mc.end);
            self.state = .content;
        }
    }
};

/// Non-streaming collector using the exact same `Parser` FSM.
pub fn parseBatch(
    alloc: std.mem.Allocator,
    raw: []const u8,
    had_thinking: bool,
    schemas: ?*const ToolSchemaRegistry,
    id_prefix: []const u8,
) !CollectedOutput {
    const Collector = struct {
        alloc: std.mem.Allocator,
        reasoning: std.ArrayList(u8) = .empty,
        content: std.ArrayList(u8) = .empty,
        calls: std.ArrayList(ParsedCall) = .empty,
        cur_id: []const u8 = "",
        cur_name: []const u8 = "",
        cur_args: std.ArrayList(u8) = .empty,

        fn onReasoning(ctx: *anyopaque, text: []const u8) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            try self.reasoning.appendSlice(self.alloc, text);
        }
        fn onContent(ctx: *anyopaque, text: []const u8) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            try self.content.appendSlice(self.alloc, text);
        }
        fn onToolStart(ctx: *anyopaque, _: usize, id: []const u8, name: []const u8) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.cur_id = id;
            self.cur_name = name;
            self.cur_args.clearRetainingCapacity();
        }
        fn onToolArgs(ctx: *anyopaque, _: usize, args_delta: []const u8) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            try self.cur_args.appendSlice(self.alloc, args_delta);
        }
        fn onToolEnd(ctx: *anyopaque, _: usize) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            try self.calls.append(self.alloc, .{
                .id = self.cur_id,
                .name = self.cur_name,
                .arguments = try self.alloc.dupe(u8, self.cur_args.items),
            });
        }
    };

    var col: Collector = .{ .alloc = alloc };
    var parser = Parser.init(alloc, .{
        .ctx = &col,
        .on_reasoning = Collector.onReasoning,
        .on_content = Collector.onContent,
        .on_tool_start = Collector.onToolStart,
        .on_tool_args = Collector.onToolArgs,
        .on_tool_end = Collector.onToolEnd,
    }, had_thinking, schemas, id_prefix);
    defer parser.deinit();

    try parser.feed(raw);
    try parser.finish();
    return .{
        .reasoning = std.mem.trim(u8, try col.reasoning.toOwnedSlice(alloc), " \r\n\t"),
        .content = std.mem.trim(u8, try col.content.toOwnedSlice(alloc), " \r\n\t"),
        .tool_calls = try col.calls.toOwnedSlice(alloc),
    };
}

test "stream_parser: live incremental SVG tool call streaming with 1-byte chunks" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Register schema where write_file.content is a string (even if JSON-like!) and line_count is integer.
    const tools_json =
        \\[{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"overwrite":{"type":"boolean"}}}}}]
    ;
    const tv = try std.json.parseFromSlice(std.json.Value, a, tools_json, .{});
    var reg = ToolSchemaRegistry.init(a);
    try reg.loadFromToolsValue(tv.value);

    const Recorder = struct {
        alloc: std.mem.Allocator,
        reasoning: std.ArrayList(u8) = .empty,
        content: std.ArrayList(u8) = .empty,
        args: std.ArrayList(u8) = .empty,
        arg_chunks: usize = 0,
        tool_starts: usize = 0,
        tool_ends: usize = 0,
        tool_name: []const u8 = "",

        fn onR(ctx: *anyopaque, t: []const u8) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            try s.reasoning.appendSlice(s.alloc, t);
        }
        fn onC(ctx: *anyopaque, t: []const u8) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            try s.content.appendSlice(s.alloc, t);
        }
        fn onTS(ctx: *anyopaque, _: usize, _: []const u8, name: []const u8) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.tool_starts += 1;
            s.tool_name = name;
        }
        fn onTA(ctx: *anyopaque, _: usize, d: []const u8) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.arg_chunks += 1;
            try s.args.appendSlice(s.alloc, d);
        }
        fn onTE(ctx: *anyopaque, _: usize) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.tool_ends += 1;
        }
    };

    const full_stream =
        "Let me design the pelican → SVG carefully — step 1 ✓.\n</think>I'll create pelican.svg now.\n" ++
        "<tool_call>\n<function=write_file>\n" ++
        "<parameter=path>\npelican.svg\n</parameter>\n" ++
        "<parameter=overwrite>\ntrue\n</parameter>\n" ++
        "<parameter=content>\n<svg viewBox=\"0 0 400 300\">\n  <g><path d=\"M0 0 L10 10\"/></g>\n</svg>\n</parameter>\n" ++
        "</function>\n</tool_call>";

    var rec: Recorder = .{ .alloc = a };
    var p = Parser.init(a, .{
        .ctx = &rec,
        .on_reasoning = Recorder.onR,
        .on_content = Recorder.onC,
        .on_tool_start = Recorder.onTS,
        .on_tool_args = Recorder.onTA,
        .on_tool_end = Recorder.onTE,
    }, true, &reg, "test");
    defer p.deinit();

    // Feed 1 byte at a time to stress UTF-8 splits and tag boundary detection!
    for (full_stream) |ch| {
        const slice = [_]u8{ch};
        try p.feed(&slice);
    }
    try p.finish();

    try std.testing.expectEqualStrings("Let me design the pelican → SVG carefully — step 1 ✓.\n", rec.reasoning.items);
    try std.testing.expectEqualStrings("I'll create pelican.svg now.\n", rec.content.items);
    try std.testing.expectEqual(@as(usize, 1), rec.tool_starts);
    try std.testing.expectEqual(@as(usize, 1), rec.tool_ends);
    try std.testing.expectEqualStrings("write_file", rec.tool_name);
    // Verify incremental live streaming happened (many arg_chunks, not 1 monolithic blob)!
    try std.testing.expect(rec.arg_chunks > 20);

    // Verify assembled arguments are 100% valid JSON with exact types & SVG content!
    const parsed = try std.json.parseFromSlice(std.json.Value, a, rec.args.items, .{});
    try std.testing.expect(parsed.value == .object);
    try std.testing.expectEqualStrings("pelican.svg", parsed.value.object.get("path").?.string);
    try std.testing.expect(parsed.value.object.get("overwrite").?.bool == true);
    try std.testing.expectEqualStrings("<svg viewBox=\"0 0 400 300\">\n  <g><path d=\"M0 0 L10 10\"/></g>\n</svg>", parsed.value.object.get("content").?.string);
}

test "stream_parser: schema keeps JSON file content as string, handles truncation & JSON tool calls" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const tools_json =
        \\[{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}}]
    ;
    const tv = try std.json.parseFromSlice(std.json.Value, a, tools_json, .{});
    var reg = ToolSchemaRegistry.init(a);
    try reg.loadFromToolsValue(tv.value);

    // 1. JSON file content inside string parameter MUST stay a JSON string!
    const raw1 = "</think><tool_call>\n<function=write_file>\n<parameter=path>\npackage.json\n</parameter>\n<parameter=content>\n{\"name\":\"app\"}\n</parameter>\n</function>\n</tool_call>";
    const out1 = try parseBatch(a, raw1, true, &reg, "t1");
    try std.testing.expectEqual(@as(usize, 1), out1.tool_calls.len);
    const p1 = try std.json.parseFromSlice(std.json.Value, a, out1.tool_calls[0].arguments, .{});
    try std.testing.expect(p1.value.object.get("content").? == .string);
    try std.testing.expectEqualStrings("{\"name\":\"app\"}", p1.value.object.get("content").?.string);

    // 2. Truncated mid-parameter still closes valid JSON!
    const raw2 = "</think><tool_call>\n<function=write_file>\n<parameter=path>\na.svg\n</parameter>\n<parameter=content>\n<svg><rect";
    const out2 = try parseBatch(a, raw2, true, &reg, "t2");
    try std.testing.expectEqual(@as(usize, 1), out2.tool_calls.len);
    const p2 = try std.json.parseFromSlice(std.json.Value, a, out2.tool_calls[0].arguments, .{});
    try std.testing.expectEqualStrings("<svg><rect", p2.value.object.get("content").?.string);

    // 3. Multiple tool calls + fallback JSON tool call + SVG in visible content!
    const raw3 = "Look: <svg><path/></svg><tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.txt\"}}\n</tool_call><tool_call>\n<function=write_file>\n<parameter=path>\nb.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>";
    const out3 = try parseBatch(a, raw3, false, &reg, "t3");
    try std.testing.expectEqualStrings("Look: <svg><path/></svg>", out3.content);
    try std.testing.expectEqual(@as(usize, 2), out3.tool_calls.len);
    try std.testing.expectEqualStrings("read_file", out3.tool_calls[0].name);
    try std.testing.expectEqualStrings("write_file", out3.tool_calls[1].name);
}
