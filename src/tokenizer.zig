const std = @import("std");
const gguf = @import("gguf.zig");
const g = @import("geometry.zig");
const unicode = @import("unicode_classes.zig");

const Allocator = std.mem.Allocator;
const Token = u32;

const Byte = struct { len: usize, bytes: [4]u8 };

pub const CjkGuard = enum {
    auto,
    on,
    off,

    pub fn parse(s: []const u8) !CjkGuard {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "on") or std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "1")) return .on;
        if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "0")) return .off;
        return error.InvalidCjkGuard;
    }

    pub fn name(self: CjkGuard) []const u8 {
        return switch (self) {
            .auto => "auto",
            .on => "on",
            .off => "off",
        };
    }
};

pub const Tokenizer = struct {
    alloc: Allocator,
    words: [][]const u8,
    vocab: std.StringHashMapUnmanaged(Token) = .empty,
    merges: std.StringHashMapUnmanaged(u32) = .empty,
    specials: std.ArrayList(Token) = .empty,
    special_flags: []bool,
    cjk_flags: []bool,
    byte_map: [256]Byte,
    rev_byte_map: [68]u8,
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
        errdefer alloc.free(flags);
        const cjk_flags = try alloc.alloc(bool, words.len);
        var self: Tokenizer = .{
            .alloc = alloc,
            .words = words,
            .special_flags = flags,
            .cjk_flags = cjk_flags,
            .byte_map = byteMap(),
            .rev_byte_map = revByteMap(),
            .eos = eos,
            .template = template,
        };
        errdefer {
            alloc.free(cjk_flags);
            self.vocab.deinit(alloc);
            self.merges.deinit(alloc);
            self.specials.deinit(alloc);
        }
        try self.vocab.ensureTotalCapacity(alloc, @intCast(words.len));
        var piece_buf: [512]u8 = undefined;
        for (words, kinds, flags, cjk_flags, 0..) |word, kind, *special, *is_cjk, i| {
            const id: Token = @intCast(i);
            self.vocab.putAssumeCapacity(word, id);
            special.* = kind == 3 or kind == 4;
            if (special.*) {
                if (word.len != 0) try self.specials.append(alloc, id);
                is_cjk.* = false;
            } else {
                const raw = self.decodePieceBuf(word, &piece_buf);
                is_cjk.* = rawBytesHaveCjk(raw);
            }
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
        self.alloc.free(self.cjk_flags);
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

    fn decodePieceBuf(self: *const Tokenizer, piece: []const u8, dst: []u8) []const u8 {
        var i: usize = 0;
        var n: usize = 0;
        while (i < piece.len and n < dst.len) {
            const r = readRune(piece, i);
            const cp = r.cp;
            const b: u8 = if (isDirectByte(cp))
                @intCast(cp)
            else if (cp >= 256 and cp - 256 < self.rev_byte_map.len)
                self.rev_byte_map[cp - 256]
            else {
                i = r.end;
                continue;
            };
            dst[n] = b;
            n += 1;
            i = r.end;
        }
        return dst[0..n];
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
            const b: u8 = if (isDirectByte(cp))
                @intCast(cp)
            else if (cp >= 256 and cp - 256 < self.rev_byte_map.len)
                self.rev_byte_map[cp - 256]
            else
                return error.InvalidToken;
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

fn revByteMap() [68]u8 {
    var rev: [68]u8 = @splat(0);
    var idx: usize = 0;
    for (0..256) |byte| {
        if (isDirectByte(@intCast(byte))) continue;
        rev[idx] = @intCast(byte);
        idx += 1;
    }
    return rev;
}

/// Returns true if `cp` is a Hanzi, Kana, Hangul, Bopomofo, CJK punctuation, or fullwidth CJK codepoint.
pub fn isCjkCodepoint(cp: u21) bool {
    return (cp >= 0x1100 and cp <= 0x11FF) or // Hangul Jamo
        (cp >= 0x2E80 and cp <= 0x2FDF) or // CJK Radicals / Kangxi
        (cp >= 0x2FF0 and cp <= 0x33FF) or // CJK Punctuation, Hiragana, Katakana, Bopomofo, Hangul Compat, Enclosed CJK
        (cp >= 0x3400 and cp <= 0x4DBF) or // CJK Unified Ideographs Ext A
        (cp >= 0x4E00 and cp <= 0x9FFF) or // CJK Unified Ideographs (core Hanzi)
        (cp >= 0xA960 and cp <= 0xA97F) or // Hangul Jamo Ext A
        (cp >= 0xAC00 and cp <= 0xD7FF) or // Hangul Syllables & Jamo Ext B
        (cp >= 0xF900 and cp <= 0xFAFF) or // CJK Compatibility Ideographs
        (cp >= 0xFE30 and cp <= 0xFE4F) or // CJK Compatibility Forms
        (cp >= 0xFF01 and cp <= 0xFF60) or // Fullwidth CJK punctuation / ASCII variants
        (cp >= 0xFF65 and cp <= 0xFFDC) or // Halfwidth Katakana & Hangul
        (cp >= 0x20000 and cp <= 0x2FA1F); // CJK Unified Ideographs Ext B-F & Compat Supplement
}

/// Classifies decoded BPE token bytes as CJK, catching both complete UTF-8 CJK codepoints
/// and incomplete UTF-8 lead-byte prefixes (so byte-fallback BPE tokens cannot bypass the ban).
pub fn rawBytesHaveCjk(b: []const u8) bool {
    var i: usize = 0;
    const n = b.len;
    while (i < n) {
        const c = b[i];
        if (c < 0x80) {
            i += 1;
            continue;
        }
        if (c >= 0xC2 and c <= 0xDF and i + 1 < n and b[i + 1] >= 0x80 and b[i + 1] <= 0xBF) {
            i += 2;
            continue;
        }
        if (c >= 0xE0 and c <= 0xEF and i + 2 < n and
            b[i + 1] >= 0x80 and b[i + 1] <= 0xBF and
            b[i + 2] >= 0x80 and b[i + 2] <= 0xBF)
        {
            const cp: u21 = (@as(u21, c & 0x0F) << 12) | (@as(u21, b[i + 1] & 0x3F) << 6) | @as(u21, b[i + 2] & 0x3F);
            if (isCjkCodepoint(cp)) return true;
            i += 3;
            continue;
        }
        if (c >= 0xF0 and c <= 0xF4 and i + 3 < n and
            b[i + 1] >= 0x80 and b[i + 1] <= 0xBF and
            b[i + 2] >= 0x80 and b[i + 2] <= 0xBF and
            b[i + 3] >= 0x80 and b[i + 3] <= 0xBF)
        {
            const cp: u21 = (@as(u21, c & 0x07) << 18) | (@as(u21, b[i + 1] & 0x3F) << 12) | (@as(u21, b[i + 2] & 0x3F) << 6) | @as(u21, b[i + 3] & 0x3F);
            if (isCjkCodepoint(cp)) return true;
            i += 4;
            continue;
        }
        // Incomplete UTF-8 prefix: block lead bytes that can only start CJK/Hanzi/Kana/Hangul characters.
        if ((c >= 0xE3 and c <= 0xE9) or (c >= 0xEB and c <= 0xED)) return true;
        if (c == 0xEA and i + 1 < n and (b[i + 1] >= 0xB0 or b[i + 1] == 0xA5)) return true;
        if (c == 0xEF and i + 1 < n and ((b[i + 1] >= 0xA4 and b[i + 1] <= 0xAB) or b[i + 1] == 0xBC or b[i + 1] == 0xBD)) return true;
        if (c == 0xF0 and i + 1 < n and b[i + 1] >= 0xA0 and b[i + 1] <= 0xAF) return true;
        i += 1;
    }
    return false;
}

/// Returns true if UTF-8 `text` contains any CJK/Hanzi/Kana/Hangul/fullwidth codepoint.
pub fn textContainsCjk(text: []const u8) bool {
    var i: usize = 0;
    while (i < text.len) {
        const r = readRune(text, i);
        if (isCjkCodepoint(r.cp)) return true;
        i = r.end;
    }
    return false;
}

fn lowerRune(cp: u21) u21 {
    if (cp >= 'A' and cp <= 'Z') return cp + 32;
    if (cp >= 0x0410 and cp <= 0x042F) return cp + 0x20; // Cyrillic А-Я -> а-я
    if (cp == 0x0401) return 0x0451; // Cyrillic Ё -> ё
    return cp;
}

fn isWordChar(cp: u21) bool {
    return (cp >= 'a' and cp <= 'z') or (cp >= 'A' and cp <= 'Z') or (cp >= '0' and cp <= '9') or
        (cp >= 0x0400 and cp <= 0x04FF);
}

fn matchLowerPrefix(text: []const u8, start: usize, needle_lower: []const u8) ?usize {
    var ti = start;
    var ni: usize = 0;
    while (ni < needle_lower.len) {
        if (ti >= text.len) return null;
        const tr = readRune(text, ti);
        const nr = readRune(needle_lower, ni);
        if (lowerRune(tr.cp) != nr.cp) return null;
        ti = tr.end;
        ni = nr.end;
    }
    return ti;
}

fn hasNegationBefore(text: []const u8, match_start: usize) bool {
    const win_start = match_start -| 28;
    const negs = [_][]const u8{
        "no ",     "not ",     "without ", "avoid ",  "ban ",    "never ",
        "don't ",  "dont ",    "stop ",    "zero ",   "0% ",     "без ",
        "не ",     "никаких ", "убери ",   "запрет",
    };
    var pos = win_start;
    while (pos < match_start) {
        const prev_ok = (pos == win_start) or !isWordChar(readPrevRune(text, pos));
        if (prev_ok) {
            for (negs) |neg| {
                if (matchLowerPrefix(text, pos, neg)) |end_pos| {
                    if (end_pos <= match_start) return true;
                }
            }
        }
        pos = readRune(text, pos).end;
    }
    return false;
}

fn readPrevRune(text: []const u8, pos: usize) u21 {
    if (pos == 0) return ' ';
    var p = pos - 1;
    while (p > 0 and (text[p] & 0xC0) == 0x80) : (p -= 1) {}
    return readRune(text, p).cp;
}

/// Returns true if user prompt text either contains CJK characters or explicitly mentions
/// a CJK language/script (not negated, e.g. "translate to Chinese" / "переведи на китайский").
pub fn textRequestsCjk(text: []const u8) bool {
    if (textContainsCjk(text)) return true;
    const prefix_terms = [_][]const u8{
        "chinese",    "mandarin",   "cantonese",  "hanzi",     "hanja",
        "kanji",      "japanese",   "hiragana",   "katakana",  "korean",
        "hangul",     "pinyin",     "bopomofo",   "sinogram",  "ideograph",
        "romaji",     "furigana",   "jyutping",   "wubi",      "chinois",
        "japonais",   "coréen",     "coreen",     "chinesisch", "japanisch",
        "koreanisch", "japonés",    "japones",    "coreano",   "cinese",
        "giapponese", "chiński",    "chinski",    "japoński",  "japonski",
        "koreański",  "koreanski",  "китайск",    "японск",    "корейск",
        "иероглиф",   "ханьцзы",    "кандзи",     "хираган",   "катакан",
        "хангыл",     "пиньин",     "мандаринск", "кантонск",  "ромадзи",
    };
    const exact_terms = [_][]const u8{
        "cjk", "kana", "zh-cn", "zh-tw", "zh_cn", "zh_tw", "ja-jp", "ja_jp", "ko-kr", "ko_kr",
    };
    var i: usize = 0;
    var prev_word = false;
    while (i < text.len) {
        const r = readRune(text, i);
        const cur_word = isWordChar(r.cp);
        if (!prev_word and cur_word) {
            for (prefix_terms) |term| {
                if (matchLowerPrefix(text, i, term) != null) {
                    if (!hasNegationBefore(text, i)) return true;
                }
            }
            for (exact_terms) |term| {
                if (matchLowerPrefix(text, i, term)) |end_pos| {
                    const next_word = if (end_pos < text.len) isWordChar(readRune(text, end_pos).cp) else false;
                    if (!next_word and !hasNegationBefore(text, i)) return true;
                }
            }
        }
        prev_word = cur_word;
        i = r.end;
    }
    return false;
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

test "rawBytesHaveCjk catches complete and partial UTF-8 CJK tokens without touching Cyrillic or emojis" {
    // Complete CJK tokens (Hanzi, fullwidth punct, Kana, Hangul)
    try std.testing.expect(rawBytesHaveCjk("空"));
    try std.testing.expect(rawBytesHaveCjk(" 空кообразная"));
    try std.testing.expect(rawBytesHaveCjk("，"));
    try std.testing.expect(rawBytesHaveCjk("。"));
    try std.testing.expect(rawBytesHaveCjk("の"));
    try std.testing.expect(rawBytesHaveCjk("한"));

    // Partial UTF-8 byte-fallback BPE tokens for Hanzi / Kana / Hangul / Ext-B
    try std.testing.expect(rawBytesHaveCjk(&.{ 0xE7 }));
    try std.testing.expect(rawBytesHaveCjk(&.{ 0xE7, 0xA9 }));
    try std.testing.expect(rawBytesHaveCjk(&.{ 0xE4, 0xB8 }));
    try std.testing.expect(rawBytesHaveCjk(&.{ 0xE3, 0x80 }));
    try std.testing.expect(rawBytesHaveCjk(&.{ 0xEC, 0x9D }));
    try std.testing.expect(rawBytesHaveCjk(&.{ 0xF0, 0xA0 }));

    // Non-CJK tokens must remain untouched
    try std.testing.expect(!rawBytesHaveCjk("1. Птица (соколообразная — сокол-пустельга)"));
    try std.testing.expect(!rawBytesHaveCjk("Hello, world! 42 -> 100%"));
    try std.testing.expect(!rawBytesHaveCjk("🦅"));
    try std.testing.expect(!rawBytesHaveCjk(&.{ 0xD0 })); // partial Cyrillic lead byte
    try std.testing.expect(!rawBytesHaveCjk(&.{ 0xE2, 0x80 })); // partial em-dash / punctuation
    try std.testing.expect(!rawBytesHaveCjk(&.{ 0xEF, 0xB8, 0x8F })); // emoji VS16
    try std.testing.expect(!rawBytesHaveCjk(&.{ 0xEA, 0x99, 0x80 })); // Cyrillic Ext-B
}

test "textRequestsCjk allows CJK only when prompt uses or asks for CJK" {
    try std.testing.expect(!textRequestsCjk("Answer in Russian, briefly about kestrels."));
    try std.testing.expect(!textRequestsCjk("Расскажи кратко про сокола-пустельгу."));
    try std.testing.expect(!textRequestsCjk("Answer in Russian, no Chinese characters please."));
    try std.testing.expect(!textRequestsCjk("Ответь на русском без китайских иероглифов."));
    try std.testing.expect(!textRequestsCjk("Kanada is a large country in North America."));

    try std.testing.expect(textRequestsCjk("What does 空 mean?"));
    try std.testing.expect(textRequestsCjk("Translate 'bird' to Chinese."));
    try std.testing.expect(textRequestsCjk("Переведи на КИТАЙСКИЙ слово сокол."));
    try std.testing.expect(textRequestsCjk("Explain Japanese hiragana vs katakana."));
    try std.testing.expect(textRequestsCjk("Write hello in Korean."));
    try std.testing.expect(textRequestsCjk("Use zh-CN locale formatting."));
}
