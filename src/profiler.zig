const std = @import("std");

pub const DecodeProfile = struct {
    tokens: u64 = 0,
    emb_ns: u64 = 0,
    ple_ns: u64 = 0,
    hc_att_ns: u64 = 0,
    gdn_ns: u64 = 0,
    qsa_ns: u64 = 0,
    hc_ffn_ns: u64 = 0,
    moe_enq_ns: u64 = 0,
    moe_spin_ns: u64 = 0,
    moe_l2_ns: u64 = 0,
    moe_cpu_gu_ns: u64 = 0,
    moe_cpu_dn_ns: u64 = 0,
    moe_d2d_ns: u64 = 0,
    head_ns: u64 = 0,
    prom_wait_ns: u64 = 0,
    prom_sched_ns: u64 = 0,
    total_ns: u64 = 0,
    miss_experts: u64 = 0,
    miss_layers: u64 = 0,
    promoted: u64 = 0,

    pub fn reset(self: *DecodeProfile) void {
        self.* = .{};
    }

    pub fn print(self: *DecodeProfile) void {
        if (self.tokens == 0) return;
        const n: f64 = @floatFromInt(self.tokens);
        const ms = struct {
            fn f(ns: u64, cnt: f64) f64 {
                return (@as(f64, @floatFromInt(ns)) / 1e6) / cnt;
            }
        }.f;
        const tot = ms(self.total_ns, n);
        std.debug.print(
            "[decode-prof {d} tok | {d:.2} ms/tok ({d:.1} tok/s)]\n" ++
                "  non-moe : emb={d:.2}ms ple={d:.2}ms hc_att={d:.2}ms gdn={d:.2}ms qsa={d:.2}ms hc_ffn={d:.2}ms head={d:.2}ms\n" ++
                "  moe     : enq={d:.2}ms spin(gpu_wait)={d:.2}ms l2={d:.2}ms cpu_gu={d:.2}ms cpu_dn={d:.2}ms cpu_d2d={d:.2}ms\n" ++
                "  promote : wait+evict={d:.2}ms sched+h2d={d:.2}ms | avg misses={d:.1} exp ({d:.1}/40 layers) | avg prom={d:.1}/tok\n",
            .{
                self.tokens,
                tot,
                if (tot > 0) 1000.0 / tot else 0,
                ms(self.emb_ns, n),
                ms(self.ple_ns, n),
                ms(self.hc_att_ns, n),
                ms(self.gdn_ns, n),
                ms(self.qsa_ns, n),
                ms(self.hc_ffn_ns, n),
                ms(self.head_ns, n),
                ms(self.moe_enq_ns, n),
                ms(self.moe_spin_ns, n),
                ms(self.moe_l2_ns, n),
                ms(self.moe_cpu_gu_ns, n),
                ms(self.moe_cpu_dn_ns, n),
                ms(self.moe_d2d_ns, n),
                ms(self.prom_wait_ns, n),
                ms(self.prom_sched_ns, n),
                @as(f64, @floatFromInt(self.miss_experts)) / n,
                @as(f64, @floatFromInt(self.miss_layers)) / n,
                @as(f64, @floatFromInt(self.promoted)) / n,
            },
        );
        self.reset();
    }
};
