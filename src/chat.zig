const std = @import("std");
const Tokenizer = @import("tokenizer.zig").Tokenizer;

pub const ToolCall = struct {
    id: []const u8 = "",
    name: []const u8,
    arguments: []const u8,
};

pub const Message = struct {
    role: []const u8,
    content: []const u8 = "",
    reasoning_content: ?[]const u8 = null,
    tool_calls: []const ToolCall = &.{},
    tool_call_id: ?[]const u8 = null,
    image_token_counts: []const usize = &.{},
    exact_tokens: ?[]const u32 = null,
    exact_had_thinking: bool = true,
};

fn push(alloc: std.mem.Allocator, out: *std.ArrayList(u32), tokenizer: *const Tokenizer, text: []const u8) !void {
    if (text.len == 0) return;
    const ids = try tokenizer.encode(alloc, text, false);
    defer alloc.free(ids);
    try out.appendSlice(alloc, ids);
}

fn marker(alloc: std.mem.Allocator, out: *std.ArrayList(u32), tokenizer: *const Tokenizer, text: []const u8) !void {
    const id = tokenizer.vocab.get(text) orelse return error.MissingChatMarker;
    try out.append(alloc, id);
}

fn markerOrPush(alloc: std.mem.Allocator, out: *std.ArrayList(u32), tokenizer: *const Tokenizer, text: []const u8) !void {
    if (tokenizer.vocab.get(text)) |id| {
        try out.append(alloc, id);
    } else {
        try push(alloc, out, tokenizer, text);
    }
}

fn pushToolCallXml(alloc: std.mem.Allocator, out: *std.ArrayList(u32), tokenizer: *const Tokenizer, tc: ToolCall) !void {
    try push(alloc, out, tokenizer, "\n");
    try markerOrPush(alloc, out, tokenizer, "<tool_call>");
    try push(alloc, out, tokenizer, "\n<function=");
    try push(alloc, out, tokenizer, tc.name);
    try push(alloc, out, tokenizer, ">\n");
    var parsed = std.json.parseFromSlice(std.json.Value, alloc, tc.arguments, .{}) catch null;
    defer if (parsed) |*p| p.deinit();
    if (parsed) |p| {
        if (p.value == .object) {
            var it = p.value.object.iterator();
            while (it.next()) |entry| {
                try push(alloc, out, tokenizer, "<parameter=");
                try push(alloc, out, tokenizer, entry.key_ptr.*);
                try push(alloc, out, tokenizer, ">\n");
                switch (entry.value_ptr.*) {
                    .string => |s| try push(alloc, out, tokenizer, s),
                    else => {
                        const raw = try std.json.Stringify.valueAlloc(alloc, entry.value_ptr.*, .{});
                        defer alloc.free(raw);
                        try push(alloc, out, tokenizer, raw);
                    },
                }
                try push(alloc, out, tokenizer, "\n</parameter>\n");
            }
        }
    }
    try push(alloc, out, tokenizer, "</function>\n");
    try markerOrPush(alloc, out, tokenizer, "</tool_call>");
}

pub fn promptWithToolsEffort(
    alloc: std.mem.Allocator,
    tokenizer: *const Tokenizer,
    messages: []const Message,
    tools_json: ?[]const u8,
    effort: []const u8,
) ![]u32 {
    const thinking = !std.mem.eql(u8, effort, "off");
    if (messages.len == 0) return error.EmptyPrompt;
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(alloc);

    var start_idx: usize = 0;
    try marker(alloc, &out, tokenizer, "<|im_start|>");
    try push(alloc, &out, tokenizer, "system\n");
    var wrote_sys = false;
    while (start_idx < messages.len and (std.mem.eql(u8, messages[start_idx].role, "system") or std.mem.eql(u8, messages[start_idx].role, "developer"))) : (start_idx += 1) {
        const sc = std.mem.trim(u8, messages[start_idx].content, " \r\n\t");
        if (sc.len > 0) {
            if (wrote_sys) try push(alloc, &out, tokenizer, "\n\n");
            try push(alloc, &out, tokenizer, sc);
            wrote_sys = true;
        }
    }
    if (wrote_sys) try push(alloc, &out, tokenizer, "\n\n");
    try push(alloc, &out, tokenizer, "Reasoning effort is set to ");
    try push(alloc, &out, tokenizer, effort);
    try push(alloc, &out, tokenizer, ".");
    if (tools_json) |tj| {
        if (tj.len > 2) {
            try push(alloc, &out, tokenizer,
                "\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
            try push(alloc, &out, tokenizer, tj);
            try push(alloc, &out, tokenizer,
                "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n" ++
                    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>\n\n" ++
                    "Reminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n" ++
                    "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after.");
        }
    }
    try marker(alloc, &out, tokenizer, "<|im_end|>");
    try push(alloc, &out, tokenizer, "\n");

    var idx: usize = start_idx;
    while (idx < messages.len) {
        const m = messages[idx];
        if (std.mem.eql(u8, m.role, "tool")) {
            try marker(alloc, &out, tokenizer, "<|im_start|>");
            try push(alloc, &out, tokenizer, "user\n");
            var first_tool = true;
            while (idx < messages.len and std.mem.eql(u8, messages[idx].role, "tool")) : (idx += 1) {
                if (!first_tool) try push(alloc, &out, tokenizer, "\n");
                first_tool = false;
                try push(alloc, &out, tokenizer, "<tool_response>\n");
                try push(alloc, &out, tokenizer, messages[idx].content);
                try push(alloc, &out, tokenizer, "\n</tool_response>");
            }
            try marker(alloc, &out, tokenizer, "<|im_end|>");
            try push(alloc, &out, tokenizer, "\n");
            continue;
        }
        try marker(alloc, &out, tokenizer, "<|im_start|>");
        if (std.mem.eql(u8, m.role, "assistant")) {
            try push(alloc, &out, tokenizer, "assistant\n");
            if (m.exact_tokens) |etoks| {
                try marker(alloc, &out, tokenizer, "<think>");
                if (m.exact_had_thinking) {
                    try push(alloc, &out, tokenizer, "\n");
                } else {
                    try push(alloc, &out, tokenizer, "\n\n");
                    try marker(alloc, &out, tokenizer, "</think>");
                    try push(alloc, &out, tokenizer, "\n\n");
                }
                try out.appendSlice(alloc, etoks);
            } else {
                try marker(alloc, &out, tokenizer, "<think>");
                const rc = std.mem.trim(u8, m.reasoning_content orelse "", " \r\n\t");
                if (rc.len > 0) {
                    try push(alloc, &out, tokenizer, "\n");
                    try push(alloc, &out, tokenizer, rc);
                    try push(alloc, &out, tokenizer, "\n");
                } else {
                    try push(alloc, &out, tokenizer, "\n\n");
                }
                try marker(alloc, &out, tokenizer, "</think>");
                const body = std.mem.trim(u8, m.content, " \r\n\t");
                if (body.len > 0) {
                    try push(alloc, &out, tokenizer, "\n\n");
                    try push(alloc, &out, tokenizer, body);
                }
                for (m.tool_calls) |tc| try pushToolCallXml(alloc, &out, tokenizer, tc);
            }
        } else {
            const role = if (std.mem.eql(u8, m.role, "developer") or std.mem.eql(u8, m.role, "system"))
                "system"
            else if (std.mem.eql(u8, m.role, "user"))
                "user"
            else
                return error.UnsupportedRole;
            try push(alloc, &out, tokenizer, role);
            try push(alloc, &out, tokenizer, "\n");
            for (m.image_token_counts) |n_vis| {
                try marker(alloc, &out, tokenizer, "<|vision_start|>");
                const pad_id = tokenizer.vocab.get("<|image_pad|>") orelse return error.MissingChatMarker;
                for (0..n_vis) |_| try out.append(alloc, pad_id);
                try marker(alloc, &out, tokenizer, "<|vision_end|>");
            }
            try push(alloc, &out, tokenizer, m.content);
        }
        try marker(alloc, &out, tokenizer, "<|im_end|>");
        try push(alloc, &out, tokenizer, "\n");
        idx += 1;
    }

    try marker(alloc, &out, tokenizer, "<|im_start|>");
    try push(alloc, &out, tokenizer, "assistant\n");
    try marker(alloc, &out, tokenizer, "<think>");
    if (thinking) {
        try push(alloc, &out, tokenizer, "\n");
    } else {
        try push(alloc, &out, tokenizer, "\n\n");
        try marker(alloc, &out, tokenizer, "</think>");
        try push(alloc, &out, tokenizer, "\n\n");
    }
    return out.toOwnedSlice(alloc);
}

pub fn promptWithTools(alloc: std.mem.Allocator, tokenizer: *const Tokenizer, messages: []const Message, tools_json: ?[]const u8, thinking: bool) ![]u32 {
    return promptWithToolsEffort(alloc, tokenizer, messages, tools_json, if (thinking) "high" else "off");
}

pub fn prompt(alloc: std.mem.Allocator, tokenizer: *const Tokenizer, messages: []const Message, thinking: bool) ![]u32 {
    return promptWithToolsEffort(alloc, tokenizer, messages, null, if (thinking) "high" else "off");
}
