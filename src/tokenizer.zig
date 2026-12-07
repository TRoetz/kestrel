const std = @import("std");
const gguf = @import("gguf.zig");
const g = @import("geometry.zig");
const unicode = @import("unicode_classes.zig");

const Allocator = std.mem.Allocator;
const Token = u32;

const Byte = struct { len: usize, bytes: [4]u8 };

pub const Tokenizer = struct {
    alloc: Allocator,
    words: [][]const u8,
    vocab: std.StringHashMapUnmanaged(Token) = .empty,
    merges: std.StringHashMapUnmanaged(u32) = .empty,
    specials: std.ArrayList(Token) = .empty,
    special_flags: []bool,
    byte_map: [256]Byte,
    eos: Token,
    template: []const u8,

    pub fn init(alloc: Allocator, file: *const gguf.GgufFile) !Tokenizer {
        const words = try file.readStringArray("tokenizer.ggml.tokens", alloc);
        errdefer alloc.free(words);
        if (words.len != g.vocab or !std.mem.eql(u8, file.getStr("tokenizer.ggml.pre") orelse "", "qwen4"))
            return error.WrongTokenizer;
        const ranks = try file.readStringArray("tokenizer.ggml.merges", alloc);
        defer alloc.free(ranks);
        const eos = file.getU32("tokenizer.ggml.eos_token_id") orelse return error.MissingEos;
        if (eos >= words.len) return error.InvalidEos;
        const template = file.getStr("tokenizer.chat_template") orelse return error.MissingTemplate;
        const kinds = try alloc.alloc(u32, words.len);
        defer alloc.free(kinds);
        try file.readUIntArray(u32, "tokenizer.ggml.token_type", kinds);
        const flags = try alloc.alloc(bool, words.len);
        var self: Tokenizer = .{
            .alloc = alloc,
            .words = words,
            .special_flags = flags,
            .byte_map = byteMap(),
            .eos = eos,
            .template = template,
        };
        errdefer {
            alloc.free(flags);
            self.vocab.deinit(alloc);
            self.merges.deinit(alloc);
            self.specials.deinit(alloc);
        }
        try self.vocab.ensureTotalCapacity(alloc, @intCast(words.len));
        for (words, kinds, flags, 0..) |word, kind, *special, i| {
            const id: Token = @intCast(i);
            self.vocab.putAssumeCapacity(word, id);
            special.* = kind == 3 or kind == 4;
            if (special.* and word.len != 0) try self.specials.append(alloc, id);
        }
        try self.merges.ensureTotalCapacity(alloc, @intCast(ranks.len));
        for (ranks, 0..) |entry, i| {
            const item = self.merges.getOrPutAssumeCapacity(entry);
            if (!item.found_existing) item.value_ptr.* = @intCast(i);
        }
        return self;
    }

    pub fn deinit(self: *Tokenizer) void {
        self.alloc.free(self.words);
        self.alloc.free(self.special_flags);
        self.specials.deinit(self.alloc);
        self.vocab.deinit(self.alloc);
        self.merges.deinit(self.alloc);
    }

    pub fn encode(self: *const Tokenizer, alloc: Allocator, text: []const u8, parse_specials: bool) ![]Token {
        var ids: std.ArrayList(Token) = .empty;
        errdefer ids.deinit(alloc);
        var start: usize = 0;
        if (parse_specials) {
            var i: usize = 0;
            while (i < text.len) {
                var best: ?Token = null;
                var len: usize = 0;
                for (self.specials.items) |id| {
                    const word = self.words[id];
                    if (word.len > len and std.mem.startsWith(u8, text[i..], word)) {
                        best = id;
                        len = word.len;
                    }
                }
                if (best) |id| {
                    try self.encodeText(alloc, text[start..i], &ids);
                    try ids.append(alloc, id);
                    i += len;
                    start = i;
                } else i += 1;
            }
        }
        try self.encodeText(alloc, text[start..], &ids);
        return ids.toOwnedSlice(alloc);
    }

    fn encodeText(self: *const Tokenizer, alloc: Allocator, slice: []const u8, ids: *std.ArrayList(Token)) !void {
        var start: usize = 0;
        while (start < slice.len) {
            const stop = nextChunk(slice, start);
            try self.encodeChunk(alloc, slice[start..stop], ids);
            start = stop;
        }
    }

    fn encodeChunk(self: *const Tokenizer, alloc: Allocator, bytes: []const u8, ids: *std.ArrayList(Token)) !void {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(alloc);
        const boundaries = try alloc.alloc(usize, bytes.len + 1);
        defer alloc.free(boundaries);
        for (bytes, 0..) |b, i| {
            boundaries[i] = buf.items.len;
            const symbol = self.byte_map[b];
            try buf.appendSlice(alloc, symbol.bytes[0..symbol.len]);
        }
        boundaries[bytes.len] = buf.items.len;

        if (self.vocab.get(buf.items)) |id| return ids.append(alloc, id);
        var count = bytes.len;
        var key: std.ArrayList(u8) = .empty;
        defer key.deinit(alloc);
        while (count > 1) {
            var best: u32 = std.math.maxInt(u32);
            var pair: ?usize = null;
            for (0..count - 1) |i| {
                key.clearRetainingCapacity();
                try key.appendSlice(alloc, buf.items[boundaries[i]..boundaries[i + 1]]);
                try key.append(alloc, ' ');
                try key.appendSlice(alloc, buf.items[boundaries[i + 1]..boundaries[i + 2]]);
                const rank = self.merges.get(key.items) orelse continue;
                if (rank < best) {
                    best = rank;
                    pair = i;
                }
            }
            const i = pair orelse break;
            std.mem.copyForwards(usize, boundaries[i + 1 .. count], boundaries[i + 2 .. count + 1]);
            count -= 1;
        }
        for (0..count) |i| {
            const id = self.vocab.get(buf.items[boundaries[i]..boundaries[i + 1]]) orelse return error.UnknownByte;
            try ids.append(alloc, id);
        }
    }

    pub fn appendPiece(self: *const Tokenizer, alloc: Allocator, ids: *std.ArrayList(u8), token: Token, special: bool) !void {
        if (token >= self.words.len) return error.InvalidToken;
        if (self.special_flags[token]) {
            if (special) try ids.appendSlice(alloc, self.words[token]);
            return;
        }
        const piece = self.words[token];
        var i: usize = 0;
        while (i < piece.len) {
            const r = readRune(piece, i);
            const cp = r.cp;
            const b: u8 = if (isDirectByte(cp)) @intCast(cp) else blk: {
                var next: u21 = 256;
                for (0..256) |byte| {
                    if (isDirectByte(@intCast(byte))) continue;
                    if (next == cp) break :blk @intCast(byte);
                    next += 1;
                }
                return error.InvalidToken;
            };
            try ids.append(alloc, b);
            i = r.end;
        }
    }
};

fn isDirectByte(cp: u21) bool {
    return (cp >= 33 and cp <= 126) or (cp >= 161 and cp <= 172) or (cp >= 174 and cp <= 255);
}

fn byteMap() [256]Byte {
    var map: [256]Byte = undefined;
    var mapped: u21 = 256;
    for (&map, 0..) |*entry, i| {
        var cp: u21 = @intCast(i);
        if (!isDirectByte(cp)) {
            cp = mapped;
            mapped += 1;
        }
        entry.len = std.unicode.utf8Encode(cp, &entry.bytes) catch unreachable;
    }
    return map;
}

const Rune = struct {
    cp: u21,
    flags: u8,
    end: usize,

    fn line(r: Rune) bool {
        return r.cp == '\r' or r.cp == '\n';
    }
    fn letters(r: Rune) bool {
        return r.flags & unicode.letter_mark != 0;
    }
    fn number(r: Rune) bool {
        return r.flags & unicode.number != 0;
    }
    fn space(r: Rune) bool {
        return r.flags & unicode.space != 0;
    }
    fn punctuation(r: Rune) bool {
        return r.flags == unicode.other;
    }
};

fn readRune(text: []const u8, i: usize) Rune {
    if (i == text.len) return .{ .cp = 0x110000, .flags = 0, .end = i };
    const len = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
    const cp = if (len <= text.len - i) std.unicode.utf8Decode(text[i..][0..len]) catch 0xfffd else 0xfffd;
    const width = if (cp == 0xfffd and !(len == 3 and std.mem.startsWith(u8, text[i..], "\xef\xbf\xbd"))) 1 else len;
    return .{ .cp = cp, .flags = unicode.class(cp), .end = i + width };
}

fn nextChunk(text: []const u8, start: usize) usize {
    const first = readRune(text, start);
    const second = readRune(text, first.end);
    if (first.cp == '\'' and second.cp < 128) {
        const c = std.ascii.toLower(@intCast(second.cp));
        if (std.mem.indexOfScalar(u8, "stmd", c) != null) return second.end;
        const third = readRune(text, second.end);
        if (third.cp < 128) {
            const d = std.ascii.toLower(@intCast(third.cp));
            if ((c == 'r' or c == 'v') and d == 'e' or c == 'l' and d == 'l') return third.end;
        }
    }
    if (!first.line() and !first.number() and (first.letters() or second.letters())) {
        var end = first.end;
        var r = second;
        while (r.letters()) : (r = readRune(text, r.end)) end = r.end;
        return end;
    }
    if (first.number()) return first.end;
    var pos = if (first.cp == ' ' and second.punctuation()) first.end else start;
    var r = readRune(text, pos);
    if (r.punctuation()) {
        while (r.punctuation()) {
            pos = r.end;
            r = readRune(text, pos);
        }
        while (r.line()) {
            pos = r.end;
            r = readRune(text, pos);
        }
        return pos;
    }
    if (first.space()) {
        var last_line: usize = 0;
        var before: usize = start;
        pos = start;
        r = first;
        while (r.space()) {
            before = pos;
            pos = r.end;
            if (r.line()) last_line = pos;
            r = readRune(text, pos);
        }
        if (last_line != 0) return last_line;
        if (pos < text.len and before > start) return before;
        return pos;
    }
    return first.end;
}

test "Qwen35 keeps accents and splits single digits, contractions, and last whitespace" {
    const text = " Caf\xc3\xa9\u{301} 12 they'll!!!\n  a";
    const chunks = [_][]const u8{ " Caf\xc3\xa9\u{301}", " ", "1", "2", " they", "'ll", "!!!\n", " ", " a" };
    var start: usize = 0;
    for (chunks) |want| {
        const stop = nextChunk(text, start);
        try std.testing.expectEqualStrings(want, text[start..stop]);
        start = stop;
    }
    try std.testing.expectEqual(text.len, start);
}
